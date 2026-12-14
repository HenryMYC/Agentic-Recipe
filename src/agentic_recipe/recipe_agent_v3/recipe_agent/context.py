"""Parse explicit changes separately from the model's short routing context."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .food_filter import canonical_food
from .prompts import ROUTER_CONTEXT_TEMPLATE
from .state import DialogueState
from .utils import join_cn_list, parse_taboos, says_no_taboos

_GREET_RE = re.compile(r"^(你好|您好|hi|hello|嗨|在吗|早上好|中午好|晚上好)[!！。.\s]*$", re.I)
_EXIT_RE = re.compile(r"^(退出|quit|exit|q)$", re.I)

# "换一个" command variants
_SWAP_RE = re.compile(
    r"(换一个|换一份|换一批|换个|换一下|再来一个|再来一(?:份|个)|不要这个|不喜欢这个|别重复|换菜|重新推荐)",
    re.I,
)

# how_to keywords
_HOWTO_KW_RE = re.compile(r"(怎么做|怎么烧|如何做|教我做|做法|步骤|教程)", re.I)
_MENU_RE = re.compile(r"推荐|菜单|做什么菜|能做什么|可以做什么|配菜|晚餐|午餐|早餐|一日三餐")
_HEALTH_RE = re.compile(r"减脂|控糖|低脂|低卡|少油|少盐|高蛋白|健康")
_PANTRY_CUE_RE = re.compile(
    r"(?:家里|冰箱里?)(?:还|只)?有|冰箱里?就剩|现有|我还?有|只有|食材有|(?:食材|材料)[:：]|(?:^|[，,。；;])\s*(?:今天|明天)?有"
)
_NOT_FOOD_RE = re.compile(
    r"食材|材料|推荐|菜单|今天|明天|晚餐|午餐|早餐|一日三餐|根据|给我|帮我|帮忙|请|"
    r"做什么|怎么做|做法|步骤|作为|个人|人吃|[一二两三四五六\d]道|换个|晚饭|午饭|忌口|过敏|不吃|不要|没有"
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
    part = part.rstrip("呢呀吗吧")
    part = re.sub(
        r"^(?:(?:能|请)?教我做(?:一份)?|请问|我想学|教我|请教我|想学|帮我查一下|帮我查)", "", part
    )
    return (
        re.sub(
            r"^(?:怎么做|如何做)|(?:的)?(?:怎么做|怎么烧|如何做|家常做法|做法|步骤|教程)$", "", part
        ).strip()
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
            r"(?:但|我也?|也)?(?:不能|不吃|忌口|不要|避免|不放|不加|对.+过敏)|"
            r"推荐|菜单|晚餐|午餐|早餐|能做什么|可以做什么|做什么|怎么做|做法|步骤",
            clause,
            maxsplit=1,
        )[0]
        if "过敏" in clause or "个人" in clause:
            continue
        clause = re.sub(r"^\s*[:：]?\s*(?:还有|以及)?", "", clause)
        parts.extend(re.split(r"[、和与&+＋/\s]+", clause))
    return _clean_items(
        [re.sub(r"^(?:[\d一二两三四五六]+(?:个|颗|斤|根|只)|俩)", "", x.removesuffix("了")) for x in parts]
    )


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


def router_context(state: DialogueState) -> str:
    return ROUTER_CONTEXT_TEMPLATE.format(
        taboos=join_cn_list(state.taboos),
        pantry=join_cn_list(state.pantry[-12:]),
        last_task=state.last_task_intent or "（无）",
        last_request=(state.last_task_request or "（无）")[:80],
    ) + (
        f"\n当前菜单 ID: {state.last_recipe_ids}，人数: {state.people}，"
        f"待办: {state.pending_intent} {(state.pending_request or '')[:80]}"
    )


@dataclass
class StateDelta:
    pantry: list[str]
    taboos: list[str]
    consumed: list[str]
    allowed: list[str]
    people: int | None

    def apply(self, state: DialogueState) -> None:
        def remove(items, changes):
            keys = {canonical_food(x) for x in changes}
            return [x for x in items if canonical_food(x) not in keys]

        state.pantry = remove(state.pantry, self.consumed)
        state.taboos = remove(state.taboos, self.allowed)
        state.update_pantry(self.pantry)
        state.update_taboos(self.taboos)
        if self.people:
            state.people = self.people
        if self.pantry:
            state.pending_slots.discard("pantry")
        if self.taboos:
            state.pending_slots.discard("taboos")


def parse_delta(text: str, state: DialogueState) -> StateDelta:
    # A bare “没有” may answer a slot but cannot erase prior restrictions.
    consumed, allowed = [], []
    remaining = []
    for clause in re.split(r"[，,。；;！？!?\n]", text):
        clause = clause.strip()
        used = re.fullmatch(r"(.+?)(?:用完|吃完|用光)了?", clause)
        cancel = re.fullmatch(r"(?:现在)?(?:我)?(?:可以吃|能吃)(.+?)了", clause)
        cancel = cancel or re.fullmatch(r"取消(?:对)?(.+?)(?:的)?(?:限制|忌口)", clause)
        if used:
            consumed.extend(re.split(r"[、和]", used[1]))
        elif cancel:
            allowed.extend(re.split(r"[、和]", cancel[1]))
        else:
            remaining.append(clause)
    content = "，".join(remaining)
    pantry = extract_pantry_from_text(content)
    if (
        "pantry" in state.pending_slots
        and not state.pantry
        and not pantry
        and not (
            is_greeting(text)
            or is_exit(text)
            or is_swap(text)
            or is_howto_query(text)
            or is_menu_request(text)
            or "第" in text
            or "撤销" in text
        )
    ):
        pantry = _split_ingredient_text(content)
    match = re.search(r"(?<!\d)([一两二三四五六七八九]|[1-9]\d?)\s*个?人(?:吃|份)?", text)
    people = None
    if match:
        people = (
            int(match[1])
            if match[1].isdigit()
            else "零一二三四五六七八九".index(match[1].replace("两", "二"))
        )
    return StateDelta(pantry, parse_taboos(content), consumed, allowed, people)
