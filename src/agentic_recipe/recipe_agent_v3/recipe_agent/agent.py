"""Rule-first dialogue, hybrid retrieval and grounded menu selection."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .food_filter import canonical_food, filter_candidates_by_taboos
from .llm import LLMConfig, llm_router, llm_select_recipes
from .context import (
    StateDelta,
    _auto_menu_count,
    _clean_items,
    _HEALTH_RE,
    extract_dish_query,
    extract_requested_dish_count,
    is_exit,
    is_greeting,
    is_howto_query,
    is_menu_request,
    is_swap,
    router_context,
)
from .rag_store import compact_candidates_for_selector, retrieve_recipes
from .tools import ToolRuntime
from .state import DialogueState
from .utils import (
    join_cn_list,
    looks_like_provide_info,
    says_no_taboos,
    wants_new_from_text,
)

logger = logging.getLogger(__name__)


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
    store: ToolRuntime,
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
        pool.sort(key=lambda x: (x[0].get("personal", (0, 0)), x[2], x[3]), reverse=True)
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
    rest.sort(
        key=lambda x: ((x[1] not in used_anchors), x[0].get("personal", (0, 0)), x[2], x[3]), reverse=True
    )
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


@dataclass
class Answer:
    raw: str
    status: str = "ok"
    evidence: list[dict] = field(default_factory=list)


def plan_turn(
    state: DialogueState,
    store: ToolRuntime,
    tokenizer: Any,
    model: Any,
    *,
    user_text: str,
    delta: StateDelta,
    llm_cfg: Optional[LLMConfig] = None,
    on_intent: Callable[[str], None] | None = None,
) -> Answer:
    # Observe the branch actually taken, even when its tool later raises.
    def route(intent: str) -> None:
        if on_intent is not None:
            on_intent(intent)

    llm_cfg = llm_cfg or LLMConfig()
    t = (user_text or "").strip()
    if not t:
        route("other")
        return Answer("你想做什么？比如：‘牛排、鸡翅能做什么菜’ 或 ‘辣子鸡怎么做’。", "clarify")

    # 0) exit / greet
    if is_exit(t):
        route("exit")
        return Answer("__EXIT__")

    if is_greeting(t):
        route("greet")
        state.pending_slots = {"taboos", "pantry"}
        state.pending_intent = None
        state.pending_request = None
        state.pending_wants_new = False
        return Answer("你好，我可以帮你配菜单、查做法。\n" + _ask_for_slots(state), "clarify")

    taboos, pantry_items = delta.taboos, delta.pantry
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
            return Answer("请先说想做的菜，或告诉我现有食材。", "clarify")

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
            return Answer(_ask_for_slots(state), "clarify")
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
    if state.pending_slots:
        route("clarify")
        return Answer(_ask_for_slots(state), "clarify")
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

    if (taboos or pantry_items or delta.consumed or delta.people) and not _HEALTH_RE.search(t):
        route("provide_info")
        summary = []
        if delta.consumed:
            summary.append(f"已移除食材 {join_cn_list(delta.consumed)}")
        if delta.people:
            summary.append(f"用餐人数 {delta.people}")
        if pantry_items:
            summary.append(f"已记录食材 {join_cn_list(pantry_items)}")
        if taboos:
            summary.append(f"已记录忌口 {join_cn_list(taboos)}")
        return Answer("。".join(summary))

    if model is None or tokenizer is None:
        route("other")
        return Answer("可以说“家里有黄瓜，推荐一道菜”，或问“番茄炒蛋怎么做”。", "clarify")

    r = llm_router(
        tokenizer,
        model,
        user_text=t,
        ctx=router_context(state),
        cfg=llm_cfg,
        allowed_intents=_ALLOWED_INTENTS,
    )

    intent: str = r.get("intent", "other")
    dish_query: str = (r.get("dish_query") or "").strip()

    # Only take model-extracted items that were present in the user message.
    rp = [x for x in _clean_items(r.get("pantry") or []) if x in t]
    rt = [x for x in _clean_items(r.get("taboos") or []) if x in t]
    if rp:
        state.update_pantry(rp)
    if rt:
        state.update_taboos(rt)
        state.meal_facts.extend(
            {"entity": x, "category": "avoid", "scope": "meal", "source": "router"} for x in rt
        )

    wants_new = bool(r.get("wants_new", False))

    # provide_info: record only, do NOT auto-retrieve
    if intent == "provide_info" or looks_like_provide_info(t):
        route("provide_info")
        if rt:
            return Answer(f"已记录忌口：{join_cn_list(rt)}")
        if rp:
            return Answer(f"已记录食材：{join_cn_list(rp)}")
        return Answer(
            "收到～你想让我：\n1) 根据食材配菜单；还是\n2) 查某道菜怎么做？\n（例如：‘牛排、鸡翅能做什么菜’ / ‘辣子鸡怎么做’）",
            "clarify",
        )

    # missing pantry gating for menu/health
    route(intent)
    if intent in {"menu", "health"} and not state.pantry:
        state.pending_slots = {"pantry"}
        state.pending_intent = intent
        state.pending_request = t
        state.pending_wants_new = wants_new
        return Answer(_ask_for_slots(state), "clarify")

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


def eligible_candidates(store, cands: List[dict], state: DialogueState):
    # Two versions of one dish may disagree about an excluded ingredient.
    kept, removed = filter_candidates_by_taboos(cands, state.taboos, state.exceptions)
    if store.memory:
        kept = store.memory.rank(kept)
    store.filtered.extend({"id": rid, "reason": "taboo"} for rid, _ in removed)
    by_dish = {}
    for candidate in kept:
        if candidate["dish"] in by_dish:
            store.filtered.append({"id": candidate["recipe_id"], "reason": "same_dish"})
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
        if type(rid) is not int or rid not in cand_ids:
            continue
        cand_ids.remove(rid)
        reason = "按当前需求从合规候选中选择"
        out.append({"recipe_id": rid, "reason": reason})
    return out


def execute_intent(
    state: DialogueState,
    store: ToolRuntime,
    tokenizer: Any,
    model: Any,
    *,
    intent: str,
    user_text: str,
    dish_query: str,
    wants_new: bool,
    llm_cfg: LLMConfig,
) -> Answer:
    exclude: Set[int] = set(state.used_recipe_ids) if wants_new else set()

    logger.info("[execute] intent=%s wants_new=%s", intent, wants_new)

    # ---------------- how_to ----------------
    if intent == "how_to":
        base = (dish_query or "").strip() or extract_dish_query(user_text)
        # The demo index contains literal names. Paraphrases are for vector search.
        queries = [base]
        if store.expand_queries:
            queries = [f"{base}怎么做", f"{base} 的做法", f"{base} 家常做法", f"{base} 详细做法", base]
        views = ["how_to", "keyword"]
        logger.info("[how_to] retrieve views=%s k=%s", views, 12)
        cands = retrieve_multi(store, queries=queries, views=views, k=12, exclude_recipe_ids=exclude)
        cands, removed = eligible_candidates(store, cands, state)
        logger.info("[how_to] retrieved=%s removed_by_taboos=%s", len(cands), len(removed))

        if not cands:
            if removed:
                return Answer("当前找到的做法都含有忌口食材，请换一道菜。", "no_solution")
            return Answer("没有找到匹配的做法，请试试其他菜名。", "no_solution")

        best = cands[0]
        obj = {"dishes": [_final_dish_obj_from_candidate(best, reason="来自菜谱库检索结果，按原步骤整理")]}
        state.last_task_intent = "how_to"
        state.last_task_request = user_text
        state.last_dish_query = base
        state.last_recipe_ids = [int(best["recipe_id"])]
        state.used_recipe_ids.add(int(best["recipe_id"]))
        return Answer(json.dumps(obj, ensure_ascii=False))

    # ---------------- menu ----------------
    if intent == "menu":
        pantry = _clean_items(state.pantry)
        if not pantry:
            return Answer(_ask_for_pantry(), "clarify")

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

        logger.info("[menu] retrieve views=%s k=%s", views, k)
        cands = retrieve_multi(store, queries=queries, views=views, k=k, exclude_recipe_ids=exclude)
        cands, removed = eligible_candidates(store, cands, state)
        logger.info("[menu] retrieved=%s removed_by_taboos=%s", len(cands), len(removed))

        if not cands:
            if removed:
                return Answer(
                    "检索到的候选都含有忌口食材，暂时没有合适的菜。请补充其他食材。", "no_solution"
                )
            return Answer("没有找到匹配的菜谱。可以用“家里有黄瓜”这样的说法补充其他食材。", "no_solution")

        picked = pick_diverse_menu(cands, pantry, n=n)
        if not picked:
            return Answer("候选菜谱没有用到你的现有食材。请补充其他食材或换个菜名。", "no_solution")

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

        return Answer(json.dumps(obj, ensure_ascii=False))

    # ---------------- health ----------------
    if intent == "health":
        # keep existing LLM selector path, but make retrieval query safer: rely on pantry, not raw user_text
        pantry = _clean_items(state.pantry)
        if not pantry:
            return Answer(_ask_for_pantry(), "clarify")
        pantry_str = " ".join(pantry)
        queries = [
            f"少油少盐 {pantry_str} 怎么做",
            f"减脂 {pantry_str} 怎么做",
            f"{pantry_str} 低脂 高蛋白",
        ]
        views = ["health", "keyword", "how_to"]
        k = 24
        logger.info("[health] retrieve views=%s k=%s", views, k)
        cands = retrieve_multi(store, queries=queries, views=views, k=k, exclude_recipe_ids=exclude)
        cands, removed = eligible_candidates(store, cands, state)
        logger.info("[health] retrieved=%s removed_by_taboos=%s", len(cands), len(removed))

        if not cands:
            if removed:
                return Answer(
                    "我检索到的候选大多包含你的忌口食材，暂时不适合。请补充其他食材。", "no_solution"
                )
            return Answer(
                "我在菜谱库里没检索到合适的健康做法。你能再补充 1~2 个关键食材吗？", "no_solution"
            )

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
            pantry=join_cn_list(pantry[-12:]),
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
                selected2.append({"recipe_id": rid, "reason": "按当前需求检索并过滤忌口"})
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

        return Answer(json.dumps(obj, ensure_ascii=False))

    # ---------------- rag_qa / other ----------------
    if intent == "rag_qa":
        return Answer(
            "你想追问哪道菜？可以说：‘刚才那道需要焯水吗？’ 或直接给菜名：‘红烧肉怎么做’。", "clarify"
        )

    return Answer("你想让我做什么？比如：‘牛排、鸡翅能做什么菜’ / ‘辣子鸡怎么做’ / ‘减脂晚餐’。", "clarify")


def agent_step(
    state,
    store,
    tokenizer,
    model,
    *,
    user_text,
    llm_cfg=None,
    on_intent=None,
    on_trace=None,
    user_memory=None,
    day=None,
):
    """Backwards-compatible string interface for legacy scripts and evaluators."""
    from .harness import run_turn

    result = run_turn(
        state,
        store,
        tokenizer,
        model,
        user_text=user_text,
        llm_cfg=llm_cfg,
        on_intent=on_intent,
        user_memory=user_memory,
        day=day,
    )
    if on_trace:
        on_trace(result.trace)
    return result.raw
