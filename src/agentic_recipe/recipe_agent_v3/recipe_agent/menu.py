"""Operations on a particular version of the active menu."""

from __future__ import annotations

import json
import re

from .agent import Answer, _final_dish_obj_from_candidate, eligible_candidates, pick_diverse_menu
from .food_filter import candidate_violates_taboos, canonical_food
from .rag_store import retrieve_recipes
from .state import DialogueState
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
        violates, hits = candidate_violates_taboos(refs[rid], state.taboos)
        if violates:
            return Answer(
                f"第{'一二三四'[pos - 1]}道{refs[rid]['name']}含有{'、'.join(hits)}，与忌口冲突。需要一起替换吗？",
                "clarify",
            )


def replace(text, state, tools, refs):
    current = state.last_recipe_ids
    matches = _REPLACE.findall(text)
    locked = {_number(x) - 1 for x in re.findall("保留" + _POSITION, text)}
    positions = {_number(a or b) - 1 for a, b in matches}
    if not positions and locked:
        positions = set(range(len(current))) - locked
    if len(positions) != 1 or positions & locked or not (positions | locked) <= set(range(len(current))):
        return Answer("请确认要换当前菜单中的第几道菜。", "clarify")
    pos = positions.pop()
    if conflict := _conflict(state, current, refs, skip=pos):
        return conflict
    target = re.search(r"换成\s*([^，,。；;！？?!]+)", text)
    query = target[1].strip() if target else " ".join(canonical_food(x) for x in state.pantry)
    if not query:
        return Answer("请告诉我要换成哪道菜，或补充现有食材。", "clarify")
    candidates = retrieve_recipes(
        tools,
        query=query,
        views=["how_to", "keyword"] if target else ["ingredient"],
        k=32,
        exclude_recipe_ids=state.used_recipe_ids,
        dedupe_dish=False,
    )
    candidates, _ = eligible_candidates(tools, candidates, state.taboos)
    names = {r["name"] for r in refs.values()}
    choices = [c for c in candidates if c["dish"] not in names]
    if target:
        choices = [c for c in choices if query in (c["dish"], c.get("name"))]
    else:
        choices = [c for c, _ in pick_diverse_menu(choices, state.pantry, n=1)]
    if not choices:
        return Answer("没有找到满足限制的替代菜，原菜单未更换。", "no_solution")
    chosen = choices[0]
    rid = chosen["recipe_id"]
    current[pos] = rid
    state.used_recipe_ids.add(rid)
    return _as_menu(current, {**refs, rid: chosen}, "按指定位置调整菜单")


def follow_up(text, state, tools, refs):
    ids = state.last_recipe_ids
    by_id = _BY_ID.search(text)
    position = re.search(_POSITION, text)
    if state.replacement_pending and not by_id:
        return Answer("上次换菜未完成，请用原菜单的菜谱 ID 确认要查的菜。", "clarify")
    pos = _number(position[1]) - 1 if position else 0
    if not position and not by_id and len(ids) > 1:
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
    if intent == "undo":
        if not state.history:
            return Answer("没有可以撤销的换菜记录。", "clarify")
        snapshot = state.history[-1]
        if snapshot["index_version"] != tools.index_version:
            return Answer("菜谱库已更新，请重新选菜。", "clarify")
        ids = snapshot["last_recipe_ids"]
        previous = tools.lookup(ids)
        if conflict := _conflict(state, ids, previous):
            return conflict
        for key in state.menu_snapshot():
            setattr(state, key, snapshot[key])
        state.history.pop()
        return _as_menu(ids, previous, "恢复上次菜单")
    if not refs:
        return Answer("请先确认当前菜谱或重新生成菜单。", "clarify")
    if intent == "replace":
        return replace(text, state, tools, refs)
    return follow_up(text, state, tools, refs)
