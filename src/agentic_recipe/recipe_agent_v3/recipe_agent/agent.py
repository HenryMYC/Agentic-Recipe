"""Rule-first dialogue, hybrid retrieval and grounded menu selection."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .food_filter import canonical_food, filter_candidates_by_taboos
from .llm import LLMConfig, llm_router, llm_select_recipes
from .prompts import ROUTER_CONTEXT_TEMPLATE
from .rag_store import compact_candidates_for_selector, retrieve_recipes, RecipeSource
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
_SWAP_RE = re.compile(
    r"(换一个|换一批|换个|换一下|再来一个|再来一(?:份|个)|不要这个|不喜欢这个|别重复|换菜|重新推荐)", re.I
)

# how_to keywords
_HOWTO_KW_RE = re.compile(r"(怎么做|如何做|做法|步骤|教程)", re.I)
_MENU_RE = re.compile(r"推荐|菜单|做什么菜|能做什么|可以做什么|配菜|晚餐|午餐|早餐|一日三餐")
_HEALTH_RE = re.compile(r"减脂|控糖|低脂|低卡|少油|少盐|高蛋白|健康")
_PANTRY_CUE_RE = re.compile(
    r"(?:家里|冰箱里?)(?:还|只)?有|现有|我有|只有|食材有|(?:食材|材料)[:：]|(?:^|[，,。；;])\s*(?:今天|明天)?有"
)
_NOT_FOOD_RE = re.compile(
    r"食材|材料|推荐|菜单|今天|明天|晚餐|午餐|早餐|一日三餐|根据|给我|帮我|帮忙|请|"
    r"做什么|怎么做|做法|步骤|作为|个人|人吃|[一二两三四五六\d]道|换个|忌口|过敏|不吃|不要|没有"
)


def is_greeting(text: str) -> bool:
    return bool(_GREET_RE.match((text or "").strip()))


def is_exit(text: str) -> bool:
    return bool(_EXIT_RE.match((text or "").strip()))


def is_swap(text: str) -> bool:
    return bool(_SWAP_RE.search((text or "").strip()))


def is_howto_query(text: str) -> bool:
    return bool(_HOWTO_KW_RE.search((text or "").strip()))


def extract_dish_query(text: str) -> str:
    # A restriction may be in its own clause before or after the dish.
    clauses = re.split(r"[，,；;。！？?!]", text)
    part = next((c for c in clauses if is_howto_query(c)), text).strip()
    part = re.sub(r"^(?:请问|我想学|教我|请教我|想学|帮我查一下|帮我查)", "", part)
    return (
        re.sub(r"^(?:怎么做|如何做)|(?:的)?(?:怎么做|如何做|家常做法|做法|步骤|教程)$", "", part).strip()
        or text
    )


def _clean_items(items: Sequence[str]) -> List[str]:
    return list(
        dict.fromkeys(
            x.strip()
            for x in items
            if isinstance(x, str) and 0 < len(x.strip()) < 18 and not _NOT_FOOD_RE.search(x)
        )
    )


def _split_ingredient_text(text: str) -> List[str]:
    # Discard restriction clauses *before* splitting ingredient lists ("不吃蒜和花生").
    parts = []
    for clause in re.split(r"[，,；;。！？!?\n]", text):
        if says_no_taboos(clause):
            continue
        clause = re.split(
            r"(?:我也?|也)?(?:不能|不吃|忌口|不要|避免|不放|不加|对.+过敏)|"
            r"推荐|菜单|晚餐|午餐|早餐|能做什么|可以做什么|做什么|怎么做|做法|步骤",
            clause,
            maxsplit=1,
        )[0]
        if "过敏" in clause or "个人" in clause:
            continue
        clause = re.sub(r"^\s*[:：]?\s*(?:还有|以及)?", "", clause)
        parts.extend(re.split(r"[、和与&+＋/\s]+", clause))
    return _clean_items(parts)


def extract_pantry_from_text(text: str) -> List[str]:
    cue = _PANTRY_CUE_RE.search(text)
    if cue:
        return _split_ingredient_text(text[cue.end() :])
    # "鸡蛋、番茄能做什么菜" accepts bare ingredients, without interpreting
    # the time or the number of people as ingredients.
    match = re.search(r"能做什么|可以做什么|做什么菜|推荐.*菜|配.*菜", text)
    if match:
        return _split_ingredient_text(text[: match.start()])
    return []


def is_menu_request(text: str) -> bool:
    return not is_howto_query(text) and bool(_MENU_RE.search(text))


def extract_requested_dish_count(text: str) -> Optional[int]:
    numerals = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6}
    # "两个人吃，推荐一道菜" and "2 个鸡蛋" contain non-dish classifiers.
    m = re.search(r"(?<!\d)([1-6一二两三四五六])\s*(?:道|个\s*菜|菜)", text)
    if not m:
        return None
    return int(m[1]) if m[1].isdigit() else numerals[m[1]]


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
    store: RecipeSource,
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
            retrieve_recipes(
                store, query=qq, views=views, k=k, exclude_recipe_ids=exclude_recipe_ids, dedupe_dish=False
            )
        )
    if not groups:
        return []
    return _merge_candidates_by_recipe_id(groups, k=int(k))


# =============================================================================
# MENU selection (deterministic, diverse, cheap)
# =============================================================================

_PANTRY_SYNONYMS: Dict[str, List[str]] = {
    "牛排": ["牛排", "牛小排"],
    "牛肉": ["牛肉", "肥牛", "牛腩", "牛里脊", "牛筋", "牛腱"],
    "鸡翅": ["鸡翅", "翅中", "翅根", "鸡翼"],
    "鸡腿": ["鸡腿", "鸡腿肉"],
    "鸡胸": ["鸡胸", "鸡胸肉"],
    "土豆": ["土豆", "马铃薯"],
    "番茄": ["番茄", "西红柿"],
    "豆腐": ["豆腐"],
    "鸡蛋": ["鸡蛋", "蛋液"],
}


def _match_score_for_item(dish_text: str, ing_text: str, item: str) -> int:
    item = canonical_food(item)
    keys = _PANTRY_SYNONYMS.get(item, [item])
    # Titles can boost a match, but are not evidence that the ingredient is used.
    return max((4 if kw in dish_text else 1 for kw in keys if kw in ing_text), default=0)


def _candidate_primary_anchor(c: Dict[str, Any], pantry: Sequence[str]) -> Tuple[Optional[str], int]:
    """
    Return (best_pantry_item, hit_score).
    """
    ing_text = " ".join(c.get("ingredients") or [])
    dish = (c.get("dish") or "") + " " + (c.get("name") or "")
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
    scored: List[Tuple[Dict[str, Any], str, int, float]] = []
    for c in cands:
        anchor, hit = _candidate_primary_anchor(c, pantry)
        if anchor:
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
        selected.append((c, anchor))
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
        "recipe_id": int(c["recipe_id"]),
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
        qs.append("冰箱里有哪些食材？可以用顿号分隔，比如黄瓜、土豆、洋葱。")
    return "\n".join(qs) if qs else "你想做什么？比如：‘牛排、鸡翅能做什么菜’ 或 ‘辣子鸡怎么做’。"


# =============================================================================
# Main step
# =============================================================================


def agent_step(
    state: DialogueState,
    store: RecipeSource,
    tokenizer: Any,
    model: Any,
    *,
    user_text: str,
    llm_cfg: Optional[LLMConfig] = None,
    on_intent: Callable[[str], None] | None = None,
) -> str:
    # Observe the branch actually taken, even when its tool later raises.
    def route(intent: str) -> None:
        if on_intent is not None:
            on_intent(intent)

    llm_cfg = llm_cfg or LLMConfig()
    t = (user_text or "").strip()
    if not t:
        route("other")
        return "你想做什么？比如：‘牛排、鸡翅能做什么菜’ 或 ‘辣子鸡怎么做’。"

    # 0) exit / greet
    if is_exit(t):
        route("exit")
        return "__EXIT__"

    if is_greeting(t):
        route("greet")
        state.pending_slots = {"taboos", "pantry"}
        state.pending_intent = None
        state.pending_request = None
        state.pending_wants_new = False
        return "你好，我可以帮你配菜单、查做法。\n" + _ask_for_slots(state)

    # Apply new constraints before any branch, including swap, how-to and resume.
    taboos = parse_taboos(t)
    pantry_items = extract_pantry_from_text(t)
    if taboos:
        state.update_taboos(taboos)
        state.pending_slots.discard("taboos")
    if pantry_items:
        state.update_pantry(pantry_items)
        state.pending_slots.discard("pantry")

    if is_swap(t) or wants_new_from_text(t):
        if state.last_task_intent and state.last_task_request:
            route("swap")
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
        if not is_menu_request(t) and not is_howto_query(t):
            route("swap")
            return "请先说想做的菜，或告诉我现有食材。"

    if is_howto_query(t) or is_menu_request(t):
        state.clear_pending()
        if is_howto_query(t):
            route("how_to")
            return execute_intent(
                state,
                store,
                tokenizer,
                model,
                intent="how_to",
                user_text=t,
                dish_query=extract_dish_query(t),
                wants_new=False,
                llm_cfg=llm_cfg,
            )
        route("menu")
        if not state.pantry:
            state.pending_slots = {"pantry"}
            state.pending_intent = "menu"
            state.pending_request = t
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

    if "taboos" in state.pending_slots and (says_no_taboos(t) or t == "没有"):
        state.pending_slots.discard("taboos")
    if "pantry" in state.pending_slots and not state.pantry:
        # Users often answer a clarification with just "黄瓜、番茄".
        if not is_swap(t):
            pantry_items = _split_ingredient_text(t)
            state.update_pantry(pantry_items)
        if state.pantry:
            state.pending_slots.discard("pantry")

    if state.pending_slots:
        route("clarify")
        return _ask_for_slots(state)
    if state.pending_intent and state.pending_request:
        # The pantry cue may already have satisfied the last pending slot above.
        intent, request, wants_new = state.pending_intent, state.pending_request, state.pending_wants_new
        state.clear_pending()
        route(intent)
        return execute_intent(
            state,
            store,
            tokenizer,
            model,
            intent=intent,
            user_text=request,
            dish_query="",
            wants_new=wants_new,
            llm_cfg=llm_cfg,
        )

    if (taboos or pantry_items) and not _HEALTH_RE.search(t):
        route("provide_info")
        summary = []
        if pantry_items:
            summary.append(f"已记录食材 {join_cn_list(pantry_items)}")
        if taboos:
            summary.append(f"已记录忌口 {join_cn_list(taboos)}")
        return "。".join(summary)

    if model is None or tokenizer is None:
        route("other")
        return "可以说“家里有黄瓜，推荐一道菜”，或问“番茄炒蛋怎么做”。"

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

    wants_new = bool(r.get("wants_new", False))

    # provide_info: record only, do NOT auto-retrieve
    if intent == "provide_info" or looks_like_provide_info(t):
        route("provide_info")
        if rt:
            return f"已记录忌口：{join_cn_list(rt)}"
        if rp:
            return f"已记录食材：{join_cn_list(rp)}"
        return "收到～你想让我：\n1) 根据食材配菜单；还是\n2) 查某道菜怎么做？\n（例如：‘牛排、鸡翅能做什么菜’ / ‘辣子鸡怎么做’）"

    # missing pantry gating for menu/health
    route(intent)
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


def _eligible_candidates(cands: List[dict], taboos: List[str]):
    # Two versions of one dish may disagree about an excluded ingredient.
    kept, removed = filter_candidates_by_taboos(cands, taboos)
    by_dish = {}
    for candidate in kept:
        by_dish.setdefault(candidate["dish"], candidate)
    return list(by_dish.values()), removed


def _validate_selected_recipe_ids(
    selected: List[Dict[str, Any]], candidates: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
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
    store: RecipeSource,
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

    logger.info("[execute] intent=%s wants_new=%s", intent, wants_new)

    # ---------------- how_to ----------------
    if intent == "how_to":
        base = (dish_query or "").strip() or extract_dish_query(user_text)
        # The demo index contains literal names. Paraphrases are for vector search.
        queries = [base]
        if store.expand_queries:
            queries = [f"{base}怎么做", f"{base} 的做法", f"{base} 家常做法", f"{base} 详细做法", base]
        views = ["how_to", "keyword"]
        logger.info("[how_to] retrieve queries=%s views=%s k=%s", queries, views, 12)
        cands = retrieve_multi(store, queries=queries, views=views, k=12, exclude_recipe_ids=exclude)
        cands, removed = _eligible_candidates(cands, state.taboos)
        logger.info("[how_to] retrieved=%s removed_by_taboos=%s", len(cands), len(removed))

        if not cands:
            if removed:
                return "当前找到的做法都含有忌口食材，请换一道菜。"
            return "没有找到匹配的做法，请试试其他菜名。"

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

        pantry_str = " ".join(canonical_food(x) for x in pantry)
        queries = [pantry_str]
        if store.expand_queries:
            queries = [f"{pantry_str} 做什么菜", f"只有{pantry_str}能做什么", pantry_str]
        views = ["ingredient"]
        k = max(24, n * 12)

        logger.info("[menu] retrieve queries=%s views=%s k=%s", queries, views, k)
        cands = retrieve_multi(store, queries=queries, views=views, k=k, exclude_recipe_ids=exclude)
        cands, removed = _eligible_candidates(cands, state.taboos)
        logger.info("[menu] retrieved=%s removed_by_taboos=%s", len(cands), len(removed))

        if not cands:
            if removed:
                return "检索到的候选都含有忌口食材，暂时没有合适的菜。请补充其他食材。"
            return "没有找到匹配的菜谱。可以用“家里有黄瓜”这样的说法补充其他食材。"

        picked = pick_diverse_menu(cands, pantry, n=n)
        if not picked:
            return "候选菜谱没有用到你的现有食材。请补充其他食材或换个菜名。"

        dishes: List[Dict[str, Any]] = []
        used: List[int] = []
        for c, anchor in picked[:n]:
            rid = int(c["recipe_id"])
            used.append(rid)
            reason = f"用到现有食材{anchor}"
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
        cands, removed = _eligible_candidates(cands, state.taboos)
        logger.info("[health] retrieved=%s removed_by_taboos=%s", len(cands), len(removed))

        if not cands:
            if removed:
                return "我检索到的候选大多包含你的忌口食材，暂时不适合。请补充其他食材。"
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
            dishes.append(
                _final_dish_obj_from_candidate(c, reason=it.get("reason") or "符合健康需求", max_steps=6)
            )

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
            cands, _ = _eligible_candidates(cands, state.taboos)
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
