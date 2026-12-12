# -*- coding: utf-8 -*-
"""
Recipe RAG Agent (v6)

Goals of this version (engineering hardening):
1) MENU retrieval query must be derived from pantry (+ minimal intent keywords), NOT raw user_text.
   - Fix: user instruction sentences (e.g. "根据家里有的食材...") should never pollute retrieval queries.
2) MENU selection must:
   - honor requested dish count (e.g. "两道菜")
   - avoid duplicates / overly-similar dishes (e.g. two chicken-wing recipes)
   - be deterministic and cheap (no long LLM "think" for taboo checking)
3) Taboo filtering is done in code (food_filter) BEFORE any LLM selection.
   - For MENU we do not call LLM selector at all.
4) Keep previously working behaviors:
   - how_to hard route ("X 怎么做")
   - explicit pantry/taboo memory updates without triggering retrieval
   - "换一个" reruns last task with exclude already-used recipe_ids
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .food_filter import filter_candidates_by_taboos
from .llm import LLMConfig, llm_router, llm_select_recipes
from .prompts import ROUTER_CONTEXT_TEMPLATE
from .rag_store import compact_candidates_for_selector, retrieve_recipes, RAGStore
from .state import DialogueState
from .utils import (
    join_cn_list,
    looks_like_provide_info,
    parse_taboos,
    says_no_taboos,
    wants_new_from_text,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Layer 0: rule gate
# =============================================================================

_GREET_RE = re.compile(r"^(你好|您好|hi|hello|嗨|在吗|早上好|中午好|晚上好)[!！。.\s]*$", re.I)
_EXIT_RE = re.compile(r"^(退出|quit|exit|q)$", re.I)

# "换一个" command variants
_SWAP_RE = re.compile(r"(换一个|换一批|换个|换一下|再来一个|再来一(?:份|个)|不要这个|不喜欢这个|别重复|换菜|重新推荐)", re.I)

# how_to keywords
_HOWTO_KW_RE = re.compile(r"(怎么做|如何做|做法|步骤|教程)", re.I)
_DISH_EXTRACT_RE = re.compile(r"^\s*(?P<dish>.+?)\s*(?:怎么做|如何做|做法|步骤|教程)\s*[?？!！。.\s]*$", re.I)

# menu keywords (ingredients -> dishes)
_MENU_RE = re.compile(r"(推荐|菜单|做什么菜|能做什么|配菜|晚餐|午餐|早餐|一日三餐)", re.I)
_HEALTH_RE = re.compile(r"(减脂|控糖|低脂|低卡|少油|少盐|高蛋白|健康)", re.I)

# explicit pantry cues
_PANTRY_CUE_RE = re.compile(r"(家里有|冰箱里有|现有|我有|只有|食材有|食材：|食材:|材料：|材料:)", re.I)

# tokens that should never be treated as "ingredients"
_PANTRY_STOP_SUBSTR = [
    "的食材", "食材", "材料", "推荐", "菜单", "晚餐", "午餐", "早餐", "一日三餐", "根据", "给我",
    "做什么", "能做什么", "怎么做", "做法", "步骤", "作为", "两道", "一道", "几道", "一个", "两个", "三道",
]


def is_greeting(text: str) -> bool:
    return bool(_GREET_RE.match((text or "").strip()))


def is_exit(text: str) -> bool:
    return bool(_EXIT_RE.match((text or "").strip()))


def is_swap(text: str) -> bool:
    return bool(_SWAP_RE.search((text or "").strip()))


def is_howto_query(text: str) -> bool:
    return bool(_HOWTO_KW_RE.search((text or "").strip()))


def extract_dish_query(text: str) -> str:
    t = (text or "").strip()
    m = _DISH_EXTRACT_RE.match(t)
    if not m:
        return t
    dish = (m.group("dish") or "").strip()
    dish = re.sub(r"[，,。.\s]+$", "", dish).strip()
    return dish or t


def _clean_items(items: Sequence[str]) -> List[str]:
    out: List[str] = []
    for x in items:
        if not isinstance(x, str):
            continue
        s = x.strip()
        if not s:
            continue
        # drop very long phrases (almost certainly not an ingredient)
        if len(s) >= 18:
            continue
        bad = False
        for sub in _PANTRY_STOP_SUBSTR:
            if sub in s:
                bad = True
                break
        if bad:
            continue
        out.append(s)
    # dedup keep order
    seen: Set[str] = set()
    dedup: List[str] = []
    for s in out:
        if s in seen:
            continue
        seen.add(s)
        dedup.append(s)
    return dedup


def _split_ingredient_text(s: str) -> List[str]:
    """
    Lightweight ingredient splitter. We intentionally do NOT try to be "smart NER";
    instead we do safe splitting + stopword filtering.
    """
    t = (s or "").strip()
    if not t:
        return []
    # normalize separators
    t = t.replace("、", ",").replace("，", ",").replace("；", ",").replace(";", ",").replace("/", ",")
    t = re.sub(r"[。！？!?\n\r]", " ", t)
    parts = [p.strip() for p in t.split(",") if p.strip()]
    if len(parts) == 1 and ("和" in parts[0] or "与" in parts[0] or "&" in parts[0] or "+" in parts[0] or "＋" in parts[0]):
        parts = [p.strip() for p in re.split(r"[和与&\+\＋]", parts[0]) if p.strip()]
    return _clean_items(parts)


def extract_pantry_from_text(text: str) -> List[str]:
    """
    Extract pantry ingredients ONLY when user explicitly lists them.

    Supported patterns:
    - "家里有鸡翅、牛排"
    - "冰箱里有 鸡翅, 牛排"
    - "牛排、鸡翅能做什么菜"  (ingredient-question style: take the prefix before '做什么菜/能做什么/推荐')

    For instruction sentences like "根据家里有的食材，给我推荐两道菜作为晚餐",
    this function should return [] (no pantry update).
    """
    t = (text or "").strip()
    if not t:
        return []

    # Pattern A: cue-based "家里有/冰箱里有/..."
    m = _PANTRY_CUE_RE.search(t)
    if m:
        tail = t[m.end():].strip()
        # Cut tail at the first obvious intent word to avoid polluting pantry
        tail = re.split(r"(推荐|菜单|晚餐|午餐|早餐|做什么|能做什么|怎么做|做法|步骤)", tail, maxsplit=1)[0]
        items = _split_ingredient_text(tail)
        return items

    # Pattern B: ingredient-question style
    # e.g. "牛排、鸡翅能做什么菜"
    qkw = re.search(r"(能做什么菜|做什么菜|能做啥|做啥|推荐.*菜|配.*菜)", t)
    if qkw:
        prefix = t[: qkw.start()].strip()
        items = _split_ingredient_text(prefix)
        return items

    return []


def is_menu_request(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if is_howto_query(t):
        return False
    # ingredient question OR explicit recommend/menu/dinner request
    if _MENU_RE.search(t):
        return True
    return False


def extract_requested_dish_count(text: str) -> Optional[int]:
    """
    Extract requested number of dishes from user text.
    Examples:
      - "推荐两道菜" -> 2
      - "给我3道菜" -> 3
      - "推荐几道菜" -> None
    """
    t = (text or "").strip()
    if not t:
        return None

    # Arabic numerals: 2道/2个/2菜
    m = re.search(r"(\d+)\s*(道|个)\s*(菜)?", t)
    if m:
        try:
            n = int(m.group(1))
            if 1 <= n <= 6:
                return n
        except Exception:
            pass

    # Chinese numerals
    cn_map = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6}
    m2 = re.search(r"([一二两三四五六])\s*(道|个)\s*(菜)?", t)
    if m2:
        n = cn_map.get(m2.group(1))
        if n:
            return n

    # "两菜一汤" style -> 2 (we ignore soup here)
    if "两菜" in t:
        return 2

    # "几道" / "几个" means unspecified
    if re.search(r"(几道|几样|几种|来点|一些|随便)", t):
        return None

    return None


def _auto_menu_count(pantry: Sequence[str]) -> int:
    """
    If user did not specify count:
    - 1 main ingredient -> 1 dish
    - 2-3 ingredients -> 2 dishes
    - 4+ ingredients -> 3 dishes (cap for demo)
    """
    n = len([x for x in pantry if isinstance(x, str) and x.strip()])
    if n <= 1:
        return 1
    if n <= 3:
        return 2
    return 3


def _router_ctx(state: DialogueState) -> str:
    return ROUTER_CONTEXT_TEMPLATE.format(
        taboos=join_cn_list(state.taboos),
        pantry=join_cn_list(state.pantry),
        last_task=state.last_task_intent or "（无）",
        last_request=(state.last_task_request or "（无）")[:80],
    )


_ALLOWED_INTENTS = {"menu", "how_to", "health", "rag_qa", "provide_info", "chitchat", "other"}


# =============================================================================
# Retrieval helpers
# =============================================================================

def _merge_candidates_by_recipe_id(groups: Sequence[List[Dict[str, Any]]], k: int) -> List[Dict[str, Any]]:
    """
    Merge multiple retrieve_recipes outputs.
    Keep the best score per recipe_id, preserve descending score order.
    """
    best: Dict[int, Dict[str, Any]] = {}
    for cands in groups:
        for c in cands:
            try:
                rid = int(c.get("recipe_id"))
            except Exception:
                continue
            prev = best.get(rid)
            if prev is None or float(c.get("score", 0.0)) > float(prev.get("score", 0.0)):
                best[rid] = c

    out = sorted(best.values(), key=lambda x: float(x.get("score", 0.0)), reverse=True)
    return out[: int(k)]


def retrieve_multi(
    store: RAGStore,
    *,
    queries: Sequence[str],
    views: Sequence[str],
    k: int,
    exclude_recipe_ids: Set[int],
) -> List[Dict[str, Any]]:
    groups: List[List[Dict[str, Any]]] = []
    for q in queries:
        qq = (q or "").strip()
        if not qq:
            continue
        groups.append(
            retrieve_recipes(store, query=qq, views=list(views), k=int(k), exclude_recipe_ids=set(exclude_recipe_ids))
        )
    if not groups:
        return []
    return _merge_candidates_by_recipe_id(groups, k=int(k))


# =============================================================================
# MENU selection (deterministic, diverse, cheap)
# =============================================================================

_PANTRY_SYNONYMS: Dict[str, List[str]] = {
    "牛排": ["牛排", "牛小排", "牛肉", "肥牛", "牛里脊"],
    "牛肉": ["牛肉", "肥牛", "牛腩", "牛里脊", "牛筋", "牛腱"],
    "鸡翅": ["鸡翅", "翅中", "翅根", "鸡翼"],
    "鸡腿": ["鸡腿", "鸡腿肉"],
    "鸡胸": ["鸡胸", "鸡胸肉"],
    "土豆": ["土豆", "马铃薯"],
    "番茄": ["番茄", "西红柿"],
    "豆腐": ["豆腐"],
    "鸡蛋": ["鸡蛋", "蛋"],
}


def _match_score_for_item(dish_text: str, ing_text: str, item: str) -> int:
    """
    Heuristic match score for a pantry item.

    We weight title hits higher than ingredient hits so that:
    - pantry="牛排" prefers dishes whose title contains "牛排"
      over dishes that only incidentally contain "牛肉".
    """
    if not item:
        return 0
    dish_text = dish_text or ""
    ing_text = ing_text or ""

    keys = _PANTRY_SYNONYMS.get(item, [item])
    score = 0
    for kw in keys:
        if not kw:
            continue
        if kw in dish_text:
            score += 3
        if kw in ing_text:
            score += 1
    return score


def _candidate_primary_anchor(c: Dict[str, Any], pantry: Sequence[str]) -> Tuple[Optional[str], int]:
    """
    Return (best_pantry_item, hit_score).
    """
    ing_text = " ".join(c.get("ingredients") or [])
    dish = (c.get("dish") or "") + " " + (c.get("name") or "")
    all_text = dish + " " + ing_text
    best_item = None
    best_score = 0
    for item in pantry:
        sc = _match_score_for_item(dish, ing_text, item)
        if sc > best_score:
            best_item, best_score = item, sc
    return best_item, best_score


def pick_diverse_menu(
    cands: List[Dict[str, Any]],
    pantry: Sequence[str],
    *,
    n: int,
) -> List[Tuple[Dict[str, Any], str]]:
    """
    Pick n dishes:
    - prefer matching each pantry item (diversity)
    - avoid picking multiple dishes anchored to the same pantry item when possible
    Returns list of (candidate, reason_anchor_item).
    """
    pantry = [x for x in pantry if isinstance(x, str) and x.strip()]
    if n <= 0:
        return []

    # Precompute anchors
    scored: List[Tuple[Dict[str, Any], Optional[str], int, float]] = []
    for c in cands:
        anchor, hit = _candidate_primary_anchor(c, pantry)
        scored.append((c, anchor, hit, float(c.get("score", 0.0))))

    # Step 1: try one dish per pantry item
    selected: List[Tuple[Dict[str, Any], str]] = []
    used_recipe: Set[int] = set()
    for item in pantry:
        # candidates that best match this item
        pool = [x for x in scored if x[1] == item and x[2] > 0]
        pool.sort(key=lambda x: (x[2], x[3]), reverse=True)
        for c, anchor, hit, sc in pool:
            rid = int(c.get("recipe_id", -1))
            if rid in used_recipe:
                continue
            selected.append((c, item))
            used_recipe.add(rid)
            break
        if len(selected) >= n:
            return selected

    # Step 2: fill remaining by high score, but prefer new anchors
    used_anchors = {a for _, a in selected}
    rest = [x for x in scored if int(x[0].get("recipe_id", -1)) not in used_recipe]
    # prefer: anchor not used, higher hit, higher score
    rest.sort(key=lambda x: ((x[1] not in used_anchors), x[2], x[3]), reverse=True)
    for c, anchor, hit, sc in rest:
        rid = int(c.get("recipe_id", -1))
        if rid in used_recipe:
            continue
        chosen_anchor = anchor or (pantry[0] if pantry else "")
        selected.append((c, chosen_anchor))
        used_recipe.add(rid)
        if len(selected) >= n:
            break

    return selected


# =============================================================================
# Response builders
# =============================================================================

def _final_dish_obj_from_candidate(
    c: Dict[str, Any],
    *,
    reason: str,
    max_ing: int = 16,
    max_steps: int = 8,
) -> Dict[str, Any]:
    return {
        "name": c.get("dish") or c.get("name") or "",
        "reason": reason,
        "ingredients": (c.get("ingredients") or [])[:max_ing],
        "steps": (c.get("steps") or [])[:max_steps],
    }


def _ask_for_pantry() -> str:
    return "我需要先知道你家里有哪些食材（用顿号/逗号分隔），比如：鸡翅、牛排、土豆。"


def _ask_for_slots(state: DialogueState) -> str:
    qs: List[str] = []
    if "taboos" in state.pending_slots:
        qs.append("你有没有忌口/过敏（例如海鲜、花生、乳制品、不能吃辣）？没有就回答“没有”。")
    if "pantry" in state.pending_slots:
        qs.append("冰箱里现在主要有哪些食材？可以用顿号分隔，比如：牛肉、土豆、洋葱。")
    return "\n".join(qs) if qs else "你想做什么？比如：‘牛排、鸡翅能做什么菜’ 或 ‘辣子鸡怎么做’。"


# =============================================================================
# Main step
# =============================================================================

def agent_step(
    state: DialogueState,
    store: RAGStore,
    tokenizer: Any,
    model: Any,
    *,
    user_text: str,
    llm_cfg: Optional[LLMConfig] = None,
) -> str:
    llm_cfg = llm_cfg or LLMConfig()
    t = (user_text or "").strip()
    if not t:
        return "你想做什么？比如：‘牛排、鸡翅能做什么菜’ 或 ‘辣子鸡怎么做’。"

    # 0) exit / greet
    if is_exit(t):
        return "__EXIT__"

    if is_greeting(t):
        state.pending_slots = {"taboos", "pantry"}
        state.pending_intent = None
        state.pending_request = None
        state.pending_wants_new = False
        return "你好～我可以帮你配菜单、做法查询、健康改良或搭配建议。\n" + _ask_for_slots(state)

    # 0.5) swap command (must be before router)
    if is_swap(t) or wants_new_from_text(t):
        if state.last_task_intent and state.last_task_request:
            return execute_intent(
                state,
                store,
                tokenizer,
                model,
                intent=state.last_task_intent,
                user_text=state.last_task_request,
                dish_query=state.last_dish_query or "",
                wants_new=True,
                llm_cfg=llm_cfg,
            )
        return "你想换哪一类？可以说：‘牛排、鸡翅能做什么菜’ 或 ‘辣子鸡怎么做’。"

    # 0.8) explicit taboo-only update
    if not says_no_taboos(t):
        taboos = _clean_items(parse_taboos(t))
        if taboos and not (is_menu_request(t) or is_howto_query(t) or _HEALTH_RE.search(t)):
            state.update_taboos(taboos)
            return f"已记录忌口：{join_cn_list(taboos)}"

    # 0.9) explicit pantry-only update
    pantry_items = extract_pantry_from_text(t)
    if pantry_items:
        # If user is answering our pending pantry question, resume later (handled below).
        # If it's pure pantry update (no new task words), just record and return.
        has_task_kw = bool(_MENU_RE.search(t) or _HEALTH_RE.search(t) or is_howto_query(t))
        if not has_task_kw and not state.pending_slots:
            state.update_pantry(pantry_items)
            return f"已记录食材：{join_cn_list(pantry_items)}"
        # else: update pantry and continue (e.g. "家里有鸡翅、牛排，推荐两道菜")

        state.update_pantry(pantry_items)

    # If we were only collecting initial slots (e.g. after greeting) but user directly asks a clear task,
    # do NOT block on pending_slots.
    if state.pending_slots and (state.pending_intent is None) and (state.pending_request is None):
        if is_howto_query(t) or is_menu_request(t) or _HEALTH_RE.search(t):
            state.pending_slots = set()

    # 1) High-confidence intent: how_to (always override pending slots)
    if is_howto_query(t):
        # clear any pending collection/task
        state.pending_slots = set()
        state.pending_intent = None
        state.pending_request = None
        state.pending_wants_new = False

        dq = extract_dish_query(t)
        return execute_intent(
            state,
            store,
            tokenizer,
            model,
            intent="how_to",
            user_text=t,
            dish_query=dq,
            wants_new=False,
            llm_cfg=llm_cfg,
        )

    # 2) High-confidence intent: menu (prefer rule over LLM for stability)
    if is_menu_request(t):
        # clear any pending collection/task
        state.pending_slots = set()
        state.pending_intent = None
        state.pending_request = None
        state.pending_wants_new = False

        # Ensure we have pantry; if not, ask
        if not state.pantry:
            state.pending_slots = {"pantry"}  # ask pantry only; taboos optional
            state.pending_intent = "menu"
            state.pending_request = t
            state.pending_wants_new = False
            return _ask_for_slots(state)

        return execute_intent(
            state,
            store,
            tokenizer,
            model,
            intent="menu",
            user_text=t,
            dish_query="",
            wants_new=False,
            llm_cfg=llm_cfg,
        )

    # 3) pending slot filling (deterministic)
    if state.pending_slots:
        # For pending pantry, treat current message as ingredient list if we still don't have pantry
        if "pantry" in state.pending_slots:
            if not state.pantry:
                # If user didn't use a cue, interpret the whole message as pantry list (safe filter)
                items = _split_ingredient_text(t)
                if items:
                    state.update_pantry(items)
            if state.pantry:
                state.pending_slots.discard("pantry")

        if "taboos" in state.pending_slots:
            if says_no_taboos(t):
                state.pending_slots.discard("taboos")
            else:
                taboos2 = _clean_items(parse_taboos(t))
                if taboos2:
                    state.update_taboos(taboos2)
                    state.pending_slots.discard("taboos")

        if state.pending_slots:
            return _ask_for_slots(state)

        # resume
        if state.pending_intent and state.pending_request:
            intent = state.pending_intent
            req = state.pending_request
            wants_new = bool(state.pending_wants_new)
            state.pending_intent = None
            state.pending_request = None
            state.pending_wants_new = False
            return execute_intent(
                state,
                store,
                tokenizer,
                model,
                intent=intent,
                user_text=req,
                dish_query=state.last_dish_query or "",
                wants_new=wants_new,
                llm_cfg=llm_cfg,
            )

        # no pending intent -> continue to intent detection on this message
# 4) Otherwise, use router
    r = llm_router(
        tokenizer,
        model,
        user_text=t,
        ctx=_router_ctx(state),
        cfg=llm_cfg,
        allowed_intents=_ALLOWED_INTENTS,
    )

    intent: str = r.get("intent", "other")
    dish_query: str = (r.get("dish_query") or "").strip()

    # only accept pantry/taboo from router if they look like real nouns
    rp = _clean_items(r.get("pantry") or [])
    rt = _clean_items(r.get("taboos") or [])
    if rp:
        state.update_pantry(rp)
    if rt:
        state.update_taboos(rt)
    if says_no_taboos(t):
        # do nothing (taboos empty)
        pass

    wants_new = bool(r.get("wants_new", False))

    # provide_info: record only, do NOT auto-retrieve
    if intent == "provide_info" or looks_like_provide_info(t):
        if rt:
            return f"已记录忌口：{join_cn_list(rt)}"
        if rp:
            return f"已记录食材：{join_cn_list(rp)}"
        return "收到～你想让我：\n1) 根据食材配菜单；还是\n2) 查某道菜怎么做？\n（例如：‘牛排、鸡翅能做什么菜’ / ‘辣子鸡怎么做’）"

    # missing pantry gating for menu/health
    if intent in {"menu", "health"} and not state.pantry:
        state.pending_slots = {"pantry"}
        state.pending_intent = intent
        state.pending_request = t
        state.pending_wants_new = wants_new
        return _ask_for_slots(state)

    # execute
    return execute_intent(
        state,
        store,
        tokenizer,
        model,
        intent=intent,
        user_text=t,
        dish_query=dish_query,
        wants_new=wants_new,
        llm_cfg=llm_cfg,
    )


# =============================================================================
# Intent execution
# =============================================================================

def _validate_selected_recipe_ids(selected: List[Dict[str, Any]], candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cand_ids = {int(c["recipe_id"]) for c in candidates}
    out: List[Dict[str, Any]] = []
    for it in selected:
        if not isinstance(it, dict):
            continue
        rid = it.get("recipe_id", None)
        if rid is None:
            continue
        try:
            rid_i = int(rid)
        except Exception:
            continue
        if rid_i not in cand_ids:
            continue
        reason = (it.get("reason") or "").strip()
        out.append({"recipe_id": rid_i, "reason": reason})
    return out


def execute_intent(
    state: DialogueState,
    store: RAGStore,
    tokenizer: Any,
    model: Any,
    *,
    intent: str,
    user_text: str,
    dish_query: str,
    wants_new: bool,
    llm_cfg: LLMConfig,
) -> str:
    exclude: Set[int] = set(state.used_recipe_ids) if wants_new else set()

    # clean pantry memory (defensive: removes previous pollution)
    state.pantry = _clean_items(state.pantry)
    state.taboos = _clean_items(state.taboos)

    logger.info(
        "[execute] intent=%s user_text=%r dish_query=%r pantry=%s taboos=%s wants_new=%s",
        intent,
        user_text,
        dish_query,
        state.pantry,
        state.taboos,
        wants_new,
    )

    # ---------------- how_to ----------------
    if intent == "how_to":
        base = (dish_query or "").strip() or extract_dish_query(user_text)
        # Query rewrite: do NOT include unrelated user_text in retrieval queries.
        queries = [
            f"{base}怎么做",
            f"{base} 的做法",
            f"{base} 家常做法",
            f"{base} 详细做法",
            base,
        ]
        views = ["how_to", "keyword"]
        logger.info("[how_to] retrieve queries=%s views=%s k=%s", queries, views, 12)
        cands = retrieve_multi(store, queries=queries, views=views, k=12, exclude_recipe_ids=exclude)
        cands, removed = filter_candidates_by_taboos(cands, state.taboos)
        logger.info("[how_to] retrieved=%s removed_by_taboos=%s", len(cands), len(removed))

        if not cands:
            if removed:
                return "我检索到的做法大多包含你的忌口食材，暂时不适合。你可以换一道菜名，或告诉我是否可以接受替代食材。"
            return "我在菜谱库里没检索到很匹配的做法。你能再补充：这道菜的别名/关键食材吗？"

        best = cands[0]
        obj = {"dishes": [_final_dish_obj_from_candidate(best, reason="来自菜谱库检索结果，按原步骤整理")]}
        state.last_task_intent = "how_to"
        state.last_task_request = user_text
        state.last_dish_query = base
        state.last_recipe_ids = [int(best["recipe_id"])]
        state.used_recipe_ids.add(int(best["recipe_id"]))
        return json.dumps(obj, ensure_ascii=False)

    # ---------------- menu ----------------
    if intent == "menu":
        pantry = _clean_items(state.pantry)
        if not pantry:
            return _ask_for_pantry()

        n = extract_requested_dish_count(user_text)
        if n is None:
            n = _auto_menu_count(pantry)
        n = max(1, min(int(n), 4))  # cap for demo stability

        pantry_str = " ".join(pantry)
        queries = [
            f"{pantry_str} 做什么菜",
            f"只有{pantry_str}能做什么",
            pantry_str,
        ]
        views = ["ingredient"]
        k = max(24, n * 12)

        logger.info("[menu] retrieve queries=%s views=%s k=%s", queries, views, k)
        cands = retrieve_multi(store, queries=queries, views=views, k=k, exclude_recipe_ids=exclude)
        cands, removed = filter_candidates_by_taboos(cands, state.taboos)
        logger.info("[menu] retrieved=%s removed_by_taboos=%s", len(cands), len(removed))

        if not cands:
            if removed:
                return "我检索到的候选大多包含你的忌口食材，暂时不适合。你可以补充更多食材，或放宽忌口范围。"
            return "我在菜谱库里没检索到合适的候选。你能再补充 1~2 个关键食材吗？"

        picked = pick_diverse_menu(cands, pantry, n=n)
        if not picked:
            picked = [(c, pantry[0]) for c in cands[:n]]

        dishes: List[Dict[str, Any]] = []
        used: List[int] = []
        for c, anchor in picked[:n]:
            rid = int(c["recipe_id"])
            used.append(rid)
            reason = f"优先使用家里已有的{anchor}，适合作为菜单候选"
            dishes.append(_final_dish_obj_from_candidate(c, reason=reason, max_steps=6))

        obj = {"dishes": dishes}

        state.last_task_intent = "menu"
        state.last_task_request = user_text
        state.last_dish_query = ""
        state.last_recipe_ids = used
        for rid in used:
            state.used_recipe_ids.add(int(rid))

        return json.dumps(obj, ensure_ascii=False)

    # ---------------- health ----------------
    if intent == "health":
        # keep existing LLM selector path, but make retrieval query safer: rely on pantry, not raw user_text
        pantry = _clean_items(state.pantry)
        if not pantry:
            return _ask_for_pantry()
        pantry_str = " ".join(pantry)
        queries = [
            f"少油少盐 {pantry_str} 怎么做",
            f"减脂 {pantry_str} 怎么做",
            f"{pantry_str} 低脂 高蛋白",
        ]
        views = ["health", "keyword", "how_to"]
        k = 24
        logger.info("[health] retrieve queries=%s views=%s k=%s", queries, views, k)
        cands = retrieve_multi(store, queries=queries, views=views, k=k, exclude_recipe_ids=exclude)
        cands, removed = filter_candidates_by_taboos(cands, state.taboos)
        logger.info("[health] retrieved=%s removed_by_taboos=%s", len(cands), len(removed))

        if not cands:
            if removed:
                return "我检索到的候选大多包含你的忌口食材，暂时不适合。你可以补充更多食材，或放宽忌口范围。"
            return "我在菜谱库里没检索到合适的健康做法。你能再补充 1~2 个关键食材吗？"

        # user asked count?
        n = extract_requested_dish_count(user_text)
        if n is None:
            n = 1
        n = max(1, min(int(n), 3))

        cand_json = compact_candidates_for_selector(cands, max_n=10)
        sel = llm_select_recipes(
            tokenizer,
            model,
            user_text=user_text,
            taboos=join_cn_list(state.taboos),
            pantry=join_cn_list(pantry),
            candidates_json=cand_json,
            cfg=llm_cfg,
        )
        selected = sel.get("selected") if isinstance(sel.get("selected"), list) else []
        selected2 = _validate_selected_recipe_ids(selected, cands)

        # enforce count deterministically
        if len(selected2) < n:
            used_ids = {int(x["recipe_id"]) for x in selected2}
            for c in cands:
                rid = int(c["recipe_id"])
                if rid in used_ids:
                    continue
                selected2.append({"recipe_id": rid, "reason": "检索排序靠前，且符合健康需求"})
                used_ids.add(rid)
                if len(selected2) >= n:
                    break

        cand_by_id = {int(c["recipe_id"]): c for c in cands}
        dishes: List[Dict[str, Any]] = []
        used: List[int] = []
        for it in selected2[:n]:
            rid = int(it["recipe_id"])
            c = cand_by_id.get(rid)
            if not c:
                continue
            used.append(rid)
            dishes.append(_final_dish_obj_from_candidate(c, reason=it.get("reason") or "符合健康需求", max_steps=6))

        obj = {"dishes": dishes}

        state.last_task_intent = "health"
        state.last_task_request = user_text
        state.last_dish_query = ""
        state.last_recipe_ids = used
        for rid in used:
            state.used_recipe_ids.add(int(rid))

        return json.dumps(obj, ensure_ascii=False)

    # ---------------- rag_qa / other ----------------
    if intent == "rag_qa":
        # minimal: if user asks follow-up, just show last recipe again
        if state.last_recipe_ids:
            rid = state.last_recipe_ids[0]
            # best effort: retrieve by last dish query
            base = (state.last_dish_query or "").strip() or (state.last_task_request or user_text)
            queries = [base, f"{base} 的做法", f"{base} 怎么做"]
            views = ["how_to", "keyword", "ingredient", "health"]
            cands = retrieve_multi(store, queries=queries, views=views, k=12, exclude_recipe_ids=set())
            cands, _ = filter_candidates_by_taboos(cands, state.taboos)
            pick = None
            for c in cands:
                if int(c.get("recipe_id", -1)) == int(rid):
                    pick = c
                    break
            if pick is None and cands:
                pick = cands[0]
            if pick:
                obj = {"dishes": [_final_dish_obj_from_candidate(pick, reason="基于上一轮检索结果回答")]}
                return json.dumps(obj, ensure_ascii=False)

        return "你想追问哪道菜？可以说：‘刚才那道需要焯水吗？’ 或直接给菜名：‘红烧肉怎么做’。"

    return "你想让我做什么？比如：‘牛排、鸡翅能做什么菜’ / ‘辣子鸡怎么做’ / ‘减脂晚餐’。"
