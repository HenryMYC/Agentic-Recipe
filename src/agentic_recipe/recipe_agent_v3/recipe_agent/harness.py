"""One turn boundary for the CLI, HTTP, legacy agent and evaluation."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from uuid import uuid4

from ...knowledge.constraints import VERSION
from .adaptation import is_edit_reply, Edit, describe, parse_edit, verify
from .agent import Answer, plan_turn, _final_dish_obj_from_candidate
from .context import parse_delta
from .decisions import Decisions
from .food_filter import candidate_violates_taboos
from .llm import usage
from .memory import MemoryTurn
from .menu import menu_turn, resume_operation
from .state import DialogueState
from .utils import join_food_lists
from .tools import Budget, ToolError, ToolRuntime, validate_menu


@dataclass
class TurnResult:
    raw: str
    status: str
    state_version: int
    menu: list[dict]
    evidence: list[dict]
    warnings: list[str]
    trace: dict
    adaptation: dict | None = None

    def fields(self):
        return dict(
            status=self.status,
            state_version=self.state_version,
            memory_version=self.trace["memory"]["version"],
            trace_id=self.trace["trace_id"],
            menu=self.menu,
            evidence=self.evidence,
            warnings=self.warnings,
            adaptation=self.adaptation,
            planning=self.trace["plan"],
        )


def _refresh(state, tools, intent, changed):
    ids = state.last_recipe_ids
    if not ids:
        return {}
    if state.index_version and state.index_version != tools.index_version:
        state.invalid_recipe_ids = ids.copy()
        return {}
    direct = intent in ("replace", "follow_up")
    if not direct and not changed:
        return {}
    # Fail closed if a source lookup itself fails.
    state.invalid_recipe_ids = ids.copy()
    refs = tools.lookup(ids) if direct else tools.call("get_recipe", ids=ids)
    state.invalid_recipe_ids = [
        rid for rid, r in refs.items() if candidate_violates_taboos(r, state.taboos, state.exceptions)[0]
    ]
    return refs


def _state_diff(before, after):
    changes = {}
    for field in ("pantry", "taboos", "used_recipe_ids"):
        old, new = set(getattr(before, field)), set(getattr(after, field))
        if old != new:
            changes[field] = dict(added=len(new - old), removed=len(old - new))
    for field in ("state_version", "last_recipe_ids", "invalid_recipe_ids", "replacement_pending"):
        old, new = getattr(before, field), getattr(after, field)
        if old != new:
            changes[field] = {"before": old, "after": new}
    for field in (
        "pending_slots",
        "pending_intent",
        "people",
        "pending_menu",
        "pending_edit",
        "pending_search",
    ):
        if getattr(before, field) != getattr(after, field):
            changes[field] = "changed"
    return changes


def _confirm_search(task, position, state, tools):
    if (
        task["index_version"] != tools.index_version
        or task.get("knowledge_version") != tools.knowledge_version
    ):
        return Answer("菜谱库或知识规则已更新，请重新查询。", "clarify")
    if not 1 <= position <= len(task["ids"]):
        state.pending_search = task
        return Answer("请回复列表中的编号，或说“取消”。", "clarify")
    rid = task["ids"][position - 1]
    with tools.skills.use("how_to"):
        ref = tools.lookup([rid])[rid]
    if candidate_violates_taboos(ref, state.taboos, state.exceptions)[0]:
        return Answer("这份菜谱与当前忌口冲突，请换一道菜。", "no_solution")
    dish = _final_dish_obj_from_candidate(dict(recipe_id=rid, **ref), reason="根据你确认的菜名回查原菜谱")
    state.last_task_intent = "how_to"
    state.last_dish_query = ref["name"]
    state.last_task_request = ref["name"] + "怎么做"
    state.last_recipe_ids = [rid]
    state.used_recipe_ids.add(rid)
    return Answer(json.dumps({"dishes": [dish]}, ensure_ascii=False))


def run_turn(
    state: DialogueState,
    store,
    tokenizer=None,
    model=None,
    *,
    user_text: str,
    llm_cfg=None,
    on_intent=None,
    budget=Budget(),
    user_memory=None,
    day=None,
    planner="auto",
) -> TurnResult:
    start = perf_counter()
    text = user_text.strip()
    tools = ToolRuntime(store, budget, planner)
    committed = deepcopy(state)
    memory = MemoryTurn(committed, user_memory, day, tools.index_version)
    search_task = committed.pending_search
    committed.pending_search = None
    choice = (
        re.fullmatch(r"(?:选)?(?:第)?([0-9]{1,3}|[一二三四五六七八九])(?:个|道|号)?[。！!]?", text)
        if search_task
        else None
    )
    if choice or (search_task and text in ("取消", "算了")):
        intent, request, content = "confirm_search", text, ""
    else:
        intent, request, content = resume_operation(committed, text, tools.index_version)
    target_date = search_task.get("target_date") if choice else None
    edit = parse_edit(text)
    resuming_edit = False
    pending = committed.pending_edit
    committed.pending_edit = None
    if not edit and pending and text in ("取消", "算了"):
        intent = "cancel_edit"
    elif (
        not edit
        and pending
        and not intent
        and pending.get("index_version") == tools.index_version
        and pending.get("knowledge_version") == tools.knowledge_version
        and (is_edit_reply(text) or (getattr(store, "catalog", None) and store.catalog.recognizes(text)))
    ):
        edit = Edit(text, pending["old"], pending["new"], "")
        resuming_edit = True
        target_date = pending.get("target_date")
    if edit:
        intent, content = "adapt", edit.remaining
        if not edit.dish:
            target_date = committed.menu_date
        committed.pending_menu = None
        committed.clear_pending()
    content = join_food_lists(content)
    memory.apply(committed, content, intent, target_date=target_date)
    delta = parse_delta(content, committed, memory.restrictions)
    delta.apply(committed)
    tools.memory = memory
    menu, evidence, warnings = [], [], []
    adaptation = proposal = None
    counters = dict(calls=0, input_tokens=0, output_tokens=0)
    tools.decisions = Decisions(store, counters, warnings)
    token = usage.set(counters)

    def route(value):
        nonlocal intent
        intent = value
        if on_intent:
            on_intent(value)

    try:
        refs = _refresh(
            committed,
            tools,
            intent,
            committed.taboos != state.taboos or committed.exceptions != state.exceptions,
        )
        draft = deepcopy(committed)
        if memory.reply:
            route("clarify" if memory.status == "clarify" else "provide_info")
            answer = Answer(memory.reply, memory.status)
        elif intent == "confirm_search":
            if choice:
                route("how_to")
                pos = int(choice[1]) if choice[1].isdigit() else "零一二三四五六七八九".index(choice[1])
                answer = _confirm_search(search_task, pos, draft, tools)
            else:
                route("cancel")
                answer = Answer("已取消选择。")
        elif intent == "cancel_edit":
            route("cancel")
            answer = Answer("已取消改做建议，保留原菜单。")
        elif edit:
            if tools.decisions.generator:
                tools.decisions.route(text, draft, "adapt", edit)
            route("adapt")
            with tools.skills.use("adapt") as skill:
                proposal, status, reply = skill.propose(edit, deepcopy(draft), tools)
            if proposal:
                citation = verify(proposal, edit, tools, draft)
                answer = Answer(describe(proposal))
            else:
                if status == "clarify":
                    draft.pending_edit = dict(
                        old=edit.old,
                        new=edit.new,
                        index_version=tools.index_version,
                        knowledge_version=tools.knowledge_version,
                    )
                answer = Answer(reply, status)
        elif intent:
            route(intent)
            answer = menu_turn(intent, request, draft, tools, refs)
        else:
            answer = plan_turn(
                draft,
                tools,
                tokenizer,
                model,
                user_text=text,
                delta=delta,
                llm_cfg=llm_cfg,
                on_intent=route,
            )
        if not answer.raw.startswith("{") and draft.taboos != committed.taboos:
            _refresh(draft, tools, intent, True)
        menu, evidence = tools.validate(answer.raw, draft, answer.evidence)
        if proposal:
            evidence = [citation]
            adaptation = proposal
        if menu:
            if intent in ("replace", "swap") and state.last_recipe_ids:
                draft.history = (state.history + [state.menu_snapshot()])[-5:]
            elif intent != "undo":
                draft.history = []
            draft.index_version = tools.index_version
            draft.menu_date = memory.target
            draft.invalid_recipe_ids = []
            draft.replacement_pending = False
            draft.clear_pending()
            draft.pending_menu = None
        else:
            if (
                draft.last_recipe_ids != state.last_recipe_ids
                or draft.used_recipe_ids != state.used_recipe_ids
            ):
                raise ToolError("unexpected_menu_change")
        for task in (draft.pending_search, draft.pending_edit):
            if task is not None:
                task["target_date"] = memory.target
        if draft.pending_menu:
            draft.pending_menu.target_date = memory.target
        draft.pending_date = memory.target if draft.pending_intent else None
        committed = draft
    except (ToolError, RuntimeError) as exc:
        if isinstance(exc, ToolError) and str(exc) in {"timeout", "unavailable", "busy"}:
            if choice:
                committed.pending_search = search_task
            if resuming_edit:
                committed.pending_edit = pending
        adaptation = None
        warnings.append(str(exc) if isinstance(exc, ToolError) else "model_error")
        answer = Answer("菜谱服务暂时异常，本轮未提交菜单，请稍后重试。", "error")
        menu, evidence = validate_menu(answer.raw, committed, {}, set(), tools.index_version)
    finally:
        usage.reset(token)

    if intent in ("replace", "swap"):
        found = {
            rid
            for event in tools.events
            if event["tool"] == "search_recipes"
            for rid in event.get("ids", [])
        }
        tools.filtered.extend(
            {"id": rid, "reason": "already_used"} for rid in sorted(found & state.used_recipe_ids)
        )
    if intent in ("replace", "swap") and not menu and state.last_recipe_ids:
        committed.replacement_pending = True
    if committed.invalid_recipe_ids:
        warnings.append("previous_menu_invalid")
    if intent != "exit":
        committed.state_version += 1
    memory_trace = memory.publish(committed)
    trace = dict(
        trace_id=uuid4().hex,
        harness_version="3",
        knowledge_version=getattr(store, "knowledge_version", VERSION),
        skills=tools.skills.events,
        plan=tools.skills.plan,
        memory=memory_trace,
        index_version=tools.index_version,
        intent=intent,
        status=answer.status,
        evidence=evidence,
        state_diff=_state_diff(state, committed),
        tools=tools.events,
        tool_calls=len(tools.events),
        filtered=tools.filtered,
        constraints=tools.constraint_events,
        model=counters,
        decisions=tools.decisions.events,
        warnings=warnings,
        ms=round((perf_counter() - start) * 1000, 3),
    )
    # Publish only after all checks. The HTTP session lock also covers the idempotency cache.
    state.__dict__.update(vars(committed))
    return TurnResult(
        answer.raw, answer.status, state.state_version, menu, evidence, warnings, trace, adaptation
    )
