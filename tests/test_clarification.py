"""Regression cases for answers to the agent's own clarification questions."""

import pytest

from agentic_recipe.evals.source import EvaluationSource
from agentic_recipe.recipe_agent_v3.recipe_agent.harness import run_turn
from agentic_recipe.recipe_agent_v3.recipe_agent.state import DialogueState

MENU = "有黄瓜、番茄和鸡蛋，不吃花生，两个人吃，推荐两道菜"
CONFLICT = "保留第一道，第二道换一个，我不吃鸡蛋了"


def ask(state, store, text):
    return run_turn(state, store, user_text=text)


def pending(store, conflict=CONFLICT):
    state = DialogueState()
    ask(state, store, MENU)
    assert state.last_recipe_ids == [104, 106]
    assert ask(state, store, conflict).status == "clarify"
    return state


def test_resume_after_restore_and_do_not_repeat(store, tmp_path):
    state = pending(store)
    state.save(tmp_path / "session")
    state = DialogueState.load(tmp_path / "session")
    result = ask(state, store, "好的，一起换吧")
    assert result.status == "ok"
    assert len(result.menu) == 2 and not ({104, 106} & set(state.last_recipe_ids))
    assert "鸡蛋" not in result.raw and "花生" not in result.raw
    assert state.history[-1]["last_recipe_ids"] == [104, 106]
    assert not state.pending_menu and not state.invalid_recipe_ids
    assert not ask(state, store, "好的").menu


def test_confirmation_retains_specific_target_and_new_constraints(store):
    state = pending(store, "保留第一道，第二道换成番茄豆腐汤，我不吃鸡蛋了")
    assert ask(state, store, "可以，也不要蒜").status == "ok"
    assert state.last_recipe_ids == [103, 107] and "蒜" in state.taboos


@pytest.mark.parametrize("reply", ["算了", "不用了", "不要一起换", "取消"])
def test_cancel_keeps_restrictions_and_never_reactivates(store, reply):
    state = pending(store)
    result = ask(state, store, reply)
    assert "取消" in result.raw and not state.pending_menu
    assert state.taboos == ["花生", "鸡蛋"] and state.invalid_recipe_ids == [104, 106]
    assert not ask(state, store, "好").menu


def test_no_solution_does_not_partially_commit(store):
    state = pending(store)
    result = ask(state, store, "一起换，也不要蒜和姜")
    assert result.status == "no_solution"
    assert state.used_recipe_ids == {104, 106} and not state.history
    assert "姜" in state.taboos


def test_failure_allows_retry_and_stale_version_blocks_replay(store):
    state = pending(store)
    faulty = EvaluationSource(store, [], None, ["timeout", "timeout"])
    assert ask(state, faulty, "确认").status == "error"
    assert state.last_recipe_ids == [104, 106] and state.pending_menu
    assert ask(state, store, "好的").status == "ok"
    state = pending(store)
    store.index_version = "changed"
    assert ask(state, store, "好的").status == "clarify"
    assert not state.pending_menu and state.last_recipe_ids == [104, 106]


def test_new_task_supersedes_confirmation(store):
    state = pending(store)
    assert ask(state, store, "南瓜小米粥怎么做").status == "ok"
    assert not ask(state, store, "好").menu
    assert state.last_recipe_ids == [123]


def test_followup_clarification_retains_original_question(store):
    state = DialogueState()
    ask(state, store, MENU)
    assert ask(state, store, "第几步放盐？").status == "clarify"
    result = ask(state, store, "第二道")
    assert result.evidence[0]["step_ids"] == [2] and result.evidence[0]["recipe_id"] == 106
    assert "第1步" not in result.raw


@pytest.mark.parametrize("blocked", [True, False])
def test_targeted_swap_respects_registered_alias_and_filters(store, blocked):
    state = DialogueState()
    ask(state, store, "冰箱有黄瓜、土豆，推荐两道菜")
    assert state.last_recipe_ids == [101, 108]
    if blocked:
        ask(state, store, "我不吃鸡蛋")
    result = ask(state, store, "第二道换成西红柿炒鸡蛋")
    if blocked:
        assert result.status == "no_solution" and state.last_recipe_ids == [101, 108]
    else:
        assert state.last_recipe_ids == [101, 105] and result.evidence[1]["recipe_id"] == 105
