"""Operations on a particular version of the active menu."""

from __future__ import annotations

import json
import re

from ...knowledge.catalog import title_key
from .adaptation import accepted_titles
from .agent import Answer, _final_dish_obj_from_candidate
from ...knowledge.constraints import decide
from .food_filter import canonical_food
from .state import DialogueState, PendingMenu
from .tools import ToolRuntime


_POSITION = r"第\s*([一二两三四五六七八九十]|\d{1,3})\s*道"
_REPLACE = re.compile(_POSITION + r"(?:菜)?(?:给我|请)?换|换(?:掉|个|一下)?\s*" + _POSITION)
_BY_ID = re.compile(r"(?:#|ID\s*[:：]?)\s*(\d{1,18})", re.I)
_FOLLOW = re.compile(r"第几步|哪一?步|第[一二三四五六七八九十\d]+步|刚才这道|这个版本|上一道")


def operation(text: str) -> str | None:
    if re.search("撤销.*(?:换|替)|恢复上次菜单|^撤销$", text):
        return "undo"
    if _REPLACE.search(text) or ("保留" in text and "换" in text):
        return "replace"
    if _FOLLOW.search(text) or _BY_ID.search(text) or (re.search(_POSITION, text) and "推荐" not in text):
        return "follow_up"
    return None


_YES = re.compile(
    r"好(?:的|啊)?|可以|是的?|行|确认|同意|没问题|(?:确认|请)?(?:一起|都|全部|两道都)?(?:替换|换掉|换)(?:吧|了)?"
)
_NO = re.compile(r"算了|取消(?:换菜)?|不(?:用|要|换|需要)(?:一起换|换)?了?|先不换|否")


def resume_operation(state, text, version):
    """Only an explicit answer to the current question may resume the saved operation."""
    task = state.pending_menu
    if not task:
        return operation(text), text, text
    first, *rest = re.split(r"[，,。！!；;]", text)
    first = first.strip()
    if _NO.fullmatch(first) or any(_NO.fullmatch(x.strip()) for x in rest):
        return "cancel", text, "，".join(x for x in rest if not _NO.fullmatch(x.strip()))
    if task.kind == "follow_up" and re.fullmatch(
        rf"(?:{_POSITION}菜?|{_BY_ID.pattern})[。！]?", text, re.I
    ):
        intent, request = "follow_up", f"{text}，{task.question}"
    elif (
        task.kind == "replace"
        and first
        and _YES.fullmatch(first)
        and not any(re.search(r"推荐|怎么做|做法|撤销|第.+道|别换|不换|不用|不要换", x) for x in rest)
    ):
        intent, request = "replace", task.question
    else:
        state.pending_menu = None
        return operation(text), text, text
    if task.ids != state.last_recipe_ids or task.index_version != version:
        return "stale", text, text
    return intent, request, text


def _matches_target(query, candidate, tools):
    names = {candidate["dish"], candidate.get("name")}
    if query in names:
        return True
    if tools.index_version == "demo-v1":
        return query in accepted_titles().get(candidate["recipe_id"], ())
    catalog = getattr(tools.source, "catalog", None)
    return bool(
        catalog
        and catalog.recognizes(query)
        and any(title_key(query) == title_key(name) for name in names if name)
    )


def _number(x):
    return int(x) if x.isdigit() else "零一二三四五六七八九十".index(x.replace("两", "二"))


def _as_menu(ids, recipes, reason):
    dishes = [
        _final_dish_obj_from_candidate({"recipe_id": rid, **recipes[rid]}, reason=reason, max_steps=6)
        for rid in ids
    ]
    return Answer(json.dumps({"dishes": dishes}, ensure_ascii=False))


def _conflict(state, ids, refs, skip=None):
    for pos, rid in enumerate(ids, 1):
        if pos - 1 == skip:
            continue
        result = decide(refs[rid], state.taboos, state.exceptions)
        if result.status == "UNKNOWN":
            return Answer(
                f"第{'一二三四'[pos - 1]}道菜的配料无法确认是否符合忌口，需要一起替换吗？", "clarify"
            )
        if result.status == "REJECT":
            hits = result.path[:1]
            return Answer(
                f"第{'一二三四'[pos - 1]}道{refs[rid]['name']}含有{'、'.join(hits)}，与忌口冲突。需要一起替换吗？",
                "clarify",
            )


def replace(text, state, tools, refs, planner):
    current = state.last_recipe_ids
    matches = _REPLACE.findall(text)
    locked = {_number(x) - 1 for x in re.findall("保留" + _POSITION, text)}
    positions = {_number(a or b) - 1 for a, b in matches}
    if not positions and locked:
        positions = set(range(len(current))) - locked
    if len(positions) != 1 or positions & locked or not (positions | locked) <= set(range(len(current))):
        return Answer("请确认要换当前菜单中的第几道菜。", "clarify")
    pos = positions.pop()
    conflicts = {i for i, rid in enumerate(current) if rid in state.invalid_recipe_ids}
    approved = set(state.pending_menu.positions) if state.pending_menu else {pos}
    if conflicts - approved:
        state.pending_menu = PendingMenu(
            "replace", current.copy(), tools.index_version, text, sorted(conflicts | {pos})
        )
        return _conflict(state, current, refs, skip=pos)
    state.pending_menu = None
    positions = conflicts | {pos}
    target = re.search(r"换成\s*([^，,。；;！？?!]+)", text)
    query = target[1].strip() if target else " ".join(canonical_food(x) for x in state.pantry)
    if not query:
        return Answer("请告诉我要换成哪道菜，或补充现有食材。", "clarify")
    with tools.skills.use("search") as search:
        candidates, _ = search.find(
            tools,
            state,
            query,
            kind="dish" if target else "pantry",
            k=32,
            exclude=state.used_recipe_ids,
            expand=False,
        )
    names = {r["name"] for r in refs.values()}
    choices = [c for c in candidates if c["dish"] not in names]
    selected = {}
    if target:
        chosen = next((c for c in choices if _matches_target(query, c, tools)), None)
        if not chosen:
            return Answer("没有找到符合限制的指定菜，原菜单未更换。", "no_solution")
        selected[pos] = chosen
        positions.remove(pos)
        if positions and not state.pantry:
            return Answer("请提供现有食材后重新换菜。", "clarify")
        if positions:
            with tools.skills.use("search") as search:
                available, _ = search.find(
                    tools,
                    state,
                    " ".join(canonical_food(x) for x in state.pantry),
                    kind="pantry",
                    k=32,
                    exclude=state.used_recipe_ids,
                    expand=False,
                )
            choices = [c for c in available if c["dish"] not in names | {chosen["dish"]}]
    locked_rows = [
        selected[i] if i in selected else dict(refs[rid], recipe_id=rid)
        for i, rid in enumerate(current)
        if i not in positions
    ]
    picked = planner.plan(tools.skills, choices, state.pantry, len(positions), text, locked_rows)
    if len(picked) != len(positions):
        return Answer("没有找到足够的合规替代菜，原菜单未更换。", "no_solution")
    for index, (choice, _) in zip(sorted(positions), picked, strict=True):
        selected[index] = choice
    for index, choice in selected.items():
        current[index] = choice["recipe_id"]
    state.used_recipe_ids.update(current)
    return _as_menu(
        current, {**refs, **{c["recipe_id"]: c for c in selected.values()}}, "按指定位置调整菜单"
    )


def follow_up(text, state, tools, refs):
    state.pending_menu = None
    ids = state.last_recipe_ids
    by_id = _BY_ID.search(text)
    position = re.search(_POSITION, text)
    if state.replacement_pending and not by_id:
        return Answer("上次换菜未完成，请用原菜单的菜谱 ID 确认要查的菜。", "clarify")
    pos = _number(position[1]) - 1 if position else 0
    if not position and not by_id and len(ids) > 1:
        state.pending_menu = PendingMenu("follow_up", ids.copy(), tools.index_version, text)
        return Answer("请告诉我要追问第几道菜，或提供当前菜谱 ID。", "clarify")
    rid = int(by_id[1]) if by_id else (ids[pos] if 0 <= pos < len(ids) else None)
    if rid not in refs or (position and not (0 <= pos < len(ids) and ids[pos] == rid)):
        return Answer("当前菜单没有这个位置或 ID，请确认所指菜品。", "clarify")
    if rid in state.invalid_recipe_ids:
        return Answer("这道菜与当前忌口冲突，请先换菜。", "clarify")

    recipe = refs[rid]
    query = re.search(r"(?:放入?|加入?|撒入?|倒入?|用)([^，,。；;！？?! ]+)", text)
    term = query[1].rstrip("呢吗呀") if query else ""
    step = re.search(r"第([一二三四五六七八九十]|\d{1,3})步", text)
    matches = [
        (i, s)
        for i, s in enumerate(recipe["steps"], 1)
        if (not term or term in s) and (not step or _number(step[1]) == i)
    ]
    detail = " ".join(f"第{i}步 {s}" for i, s in matches) or f"原文未提及{term or '该步骤'}。"
    return Answer(
        f"{recipe['name']}（#{rid}）{detail}",
        evidence=[
            {"recipe_id": rid, "index_version": tools.index_version, "step_ids": [i for i, _ in matches]}
        ],
    )


def menu_turn(intent: str, text: str, state: DialogueState, tools: ToolRuntime, refs: dict) -> Answer:
    if intent in ("cancel", "stale"):
        state.pending_menu = None
        state.replacement_pending = False
        if intent == "cancel":
            return Answer("已取消本次操作，保留原菜单和当前忌口。")
        return Answer("菜单或索引已变化，请重新指定菜品。", "clarify")
    if intent == "undo":
        if not state.history:
            return Answer("没有可以撤销的换菜记录。", "clarify")
        snapshot = state.history[-1]
        if snapshot["index_version"] != tools.index_version:
            return Answer("菜谱库已更新，请重新选菜。", "clarify")
        ids = snapshot["last_recipe_ids"]
        previous = tools.lookup(ids)
        if conflict := _conflict(state, ids, previous):
            return Answer(conflict.raw.split("。")[0] + "。无法撤销，请重新选菜。", "clarify")
        for key in state.menu_snapshot():
            setattr(state, key, snapshot.get(key))
        state.history.pop()
        return _as_menu(ids, previous, "恢复上次菜单")
    if not refs:
        return Answer("请先确认当前菜谱或重新生成菜单。", "clarify")
    if intent == "replace":
        with tools.skills.use("replace") as planner:
            return replace(text, state, tools, refs, planner)
    return follow_up(text, state, tools, refs)
