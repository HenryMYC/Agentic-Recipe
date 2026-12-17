"""Rule-first dialogue, hybrid retrieval and grounded menu selection."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from .food_filter import canonical_food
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
from .rag_store import compact_candidates_for_selector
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


def pick_diverse_menu(cands, pantry, *, n):
    """Historical Python API."""
    from .skills import Skills

    with Skills().use("menu") as planner:
        return planner.pick_diverse_menu(cands, pantry, n=n)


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
    if t in ("换个任务", "换个话题", "换一个任务", "换一个话题"):
        state.clear_pending()
        route("other")
        return Answer("你想查一道菜的做法，还是用现有食材配菜单？", "clarify")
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

    task = "how_to" if is_howto_query(t) else "menu" if is_menu_request(t) else ""
    query = extract_dish_query(t) if task == "how_to" else ""
    if store.decisions.generator and (
        task
        or not (
            state.pending_intent
            or state.pending_slots
            or taboos
            or pantry_items
            or delta.consumed
            or delta.people
        )
    ):
        task, query = store.decisions.route(t, state, task)
    if task in {"how_to", "menu"}:
        state.clear_pending()
        if task == "how_to":
            route("how_to")
            return execute_intent(
                state,
                store,
                tokenizer,
                model,
                intent="how_to",
                user_text=t,
                dish_query=query,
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
        with store.skills.use("how_to") as search:
            cands, removed = search.find(store, state, base, exclude=exclude)
            if not cands and not removed and not wants_new and store.suggestions:
                alternatives = search.alternatives(store, state)
                if alternatives:
                    state.pending_search = dict(
                        ids=[c["recipe_id"] for c in alternatives],
                        index_version=store.index_version,
                        knowledge_version=store.knowledge_version,
                    )
                    choices = "、".join(f"{i}. {c['dish']}" for i, c in enumerate(alternatives, 1))
                    return Answer(
                        f"没有完全匹配的菜名。你想做哪一道？{choices}。请回复编号，或说“取消”。", "clarify"
                    )
        logger.info("[how_to] retrieved=%s removed_by_taboos=%s", len(cands), len(removed))

        if not cands:
            if any(x["reason"] == "unknown" for x in store.filtered):
                return Answer(
                    "无法核实部分用料是否符合限制，已排除不确定做法。请确认配料或换一道菜。", "no_solution"
                )
            if removed:
                return Answer("当前找到的做法都含有忌口食材，请换一道菜。", "no_solution")
            return Answer("没有找到匹配的做法，请试试其他菜名。", "no_solution")

        best = cands[0]
        if store.decisions.generator and not wants_new:
            from agentic_recipe.ingredients import normalized

            # Exact title/alias matches take precedence over semantic variants.
            if normalized(base) != normalized(best["dish"]):
                groups = [
                    [c]
                    for c in cands[:4]
                    if c.get("personal") == best.get("personal")
                    and normalized(base) in normalized(c["dish"])
                ]
                if groups and groups[0][0] == best:
                    best = store.decisions.select(user_text, groups, store.skills, "how_to")[0]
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
        if n > 4:
            return Answer("每次最多规划四道菜，请减少菜数。", "clarify")

        pantry_str = " ".join(canonical_food(x) for x in pantry)
        with store.skills.use("menu") as planner:
            with store.skills.use("search") as search:
                cands, removed = search.find(
                    store, state, pantry_str, kind="pantry", k=max(24, n * 12), exclude=exclude
                )
            picked = planner.plan(store.skills, cands, pantry, n, user_text)
            if not wants_new:
                picked = store.decisions.menu(user_text, picked, cands, store.skills, planner, pantry, n)
        logger.info("[menu] retrieved=%s removed_by_taboos=%s", len(cands), len(removed))

        if not cands:
            if any(x["reason"] == "unknown" for x in store.filtered):
                return Answer("无法核实部分用料是否符合限制，请补充其他食材。", "no_solution")
            if removed:
                return Answer(
                    "检索到的候选都含有忌口食材，暂时没有合适的菜。请补充其他食材。", "no_solution"
                )
            return Answer("没有找到匹配的菜谱。可以用“家里有黄瓜”这样的说法补充其他食材。", "no_solution")

        if not picked and not store.skills.plan.get("candidates"):
            return Answer("候选菜谱没有用到你的现有食材。请补充其他食材或换个菜名。", "no_solution")
        if len(picked) < n and (extract_requested_dish_count(user_text) or not picked):
            return Answer("符合要求的菜谱不足，请减少菜数或补充食材。", "no_solution")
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
        with store.skills.use("health") as search:
            cands, removed = search.find(store, state, pantry_str, kind="health", k=24, exclude=exclude)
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
    planner="auto",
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
        planner=planner,
    )
    if on_trace:
        on_trace(result.trace)
    return result.raw
