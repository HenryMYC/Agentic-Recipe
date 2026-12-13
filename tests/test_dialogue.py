import json

import pytest

from agentic_recipe.recipe_agent_v3.recipe_agent.agent import (
    agent_step,
    extract_requested_dish_count,
    pick_diverse_menu,
)
from agentic_recipe.recipe_agent_v3.recipe_agent.food_filter import candidate_violates_taboos
from agentic_recipe.recipe_agent_v3.recipe_agent.state import DialogueState
from agentic_recipe.recipe_agent_v3.recipe_agent.utils import parse_taboos


def chat(store, *turns):
    state = DialogueState()
    replies = [agent_step(state, store, None, None, user_text=text) for text in turns]
    return state, replies


def test_polite_request_and_combined_restrictions(store):
    state, replies = chat(store, "帮我推荐一道菜", "冰箱里还有黄瓜，我不吃花生也不吃蒜")
    assert "冰箱" in replies[0]
    assert state.pantry == ["黄瓜"]
    assert state.taboos == ["花生", "蒜"]
    assert state.last_recipe_ids == [103]
    assert store.calls["fts"] == 1


def test_no_taboos_and_bare_pantry_in_one_reply(store):
    state, _ = chat(store, "你好", "没有忌口，鸡蛋")
    assert not state.pending_slots
    assert not state.taboos
    assert state.pantry == ["鸡蛋"]


def test_no_taboos_alone_remains_a_clarification(store):
    state, _ = chat(store, "推荐一道菜", "没忌口")
    assert state.pending_slots == {"pantry"}
    assert not state.pantry
    assert not store.calls


@pytest.mark.parametrize(
    "text,expected",
    [
        ("我对花生过敏，家里有黄瓜", ["花生"]),
        ("花生过敏", ["花生"]),
        ("过敏原是花生和鸡蛋", ["花生", "鸡蛋"]),
        ("不要这个", []),
        ("我没忌口", []),
        ("没有忌口", []),
        ("换一个，也不要加蒜", ["蒜"]),
        ("忌口：花生、蒜和鸡蛋", ["花生", "蒜", "鸡蛋"]),
    ],
)
def test_taboo_phrasing(text, expected):
    assert parse_taboos(text) == expected


@pytest.mark.parametrize(
    "turns",
    [
        ["我不吃花生", "家里有黄瓜，推荐一道菜"],
        ["我不吃花生，家里有黄瓜，推荐一道菜"],
        ["黄瓜能做什么菜，我对花生过敏"],
        ["推荐一道菜", "黄瓜，我对花生过敏"],
        ["我不吃花生，推荐一道菜", "黄瓜"],
        ["家里有黄瓜", "明天推荐一道菜，我不吃花生"],
    ],
)
def test_split_and_combined_requests_agree(store, turns):
    state, replies = chat(store, *turns)
    assert state.pantry == ["黄瓜"]
    assert state.taboos == ["花生"]
    assert not state.pending_slots and state.pending_request is None
    assert json.loads(replies[-1])["dishes"][0]["recipe_id"] == 102
    assert store.calls == {"search": 1, "fts": 1}


def test_missing_slots_are_not_tasks(store):
    state, replies = chat(store, "你好", "没有", "鸡蛋")
    assert state.pantry == ["鸡蛋"] and not state.pending_slots
    assert "鸡蛋" in replies[-1] and not store.calls


def test_no_solution_keeps_new_restrictions_and_no_extra_ids(store):
    state, replies = chat(store, "家里有黄瓜，推荐一道菜", "换一个，我不吃蒜和姜和鸡蛋")
    assert "忌口" in replies[-1]
    assert state.taboos == ["蒜", "姜", "鸡蛋"]
    assert state.used_recipe_ids == {101}
    raw = agent_step(state, store, None, None, user_text="再来一个")
    assert "忌口" in raw
    assert state.used_recipe_ids == {101}


def test_no_title_only_or_unrelated_anchor():
    fake = {"recipe_id": 1, "dish": "鸡蛋煎饼", "ingredients": ["面粉", "油"]}
    assert pick_diverse_menu([fake], ["鸡蛋"], n=1) == []
    assert pick_diverse_menu([fake], ["牛肉"], n=1) == []


@pytest.mark.parametrize(
    "text,count",
    [
        ("2 个人吃，推荐一道菜", 1),
        ("三个人吃，做2道菜", 2),
        ("还有两个鸡蛋", None),
        ("两个人吃", None),
        ("来三个菜", 3),
    ],
)
def test_people_and_quantities_are_not_dish_counts(text, count):
    assert extract_requested_dish_count(text) == count


@pytest.mark.parametrize(
    "candidate,taboo",
    [
        ({"dish": "花生酥"}, "花生"),
        ({"steps": ["最后淋上花生油"]}, "花生"),
        ({"ingredients": ["虾仁"]}, "海鲜"),
        ({"ingredients": ["西红柿"]}, "番茄"),
        ({"ingredients": ["土豆"]}, "马铃薯"),
    ],
)
def test_all_evidence_fields_are_checked(candidate, taboo):
    assert candidate_violates_taboos(candidate, [taboo])[0]
