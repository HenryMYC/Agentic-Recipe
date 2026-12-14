import json
from threading import Event

import pytest

from agentic_recipe.evals.source import EvaluationSource
from agentic_recipe.recipe_agent_v3.recipe_agent import agent
from agentic_recipe.recipe_agent_v3.recipe_agent.context import router_context
from agentic_recipe.recipe_agent_v3.recipe_agent.harness import run_turn
from agentic_recipe.recipe_agent_v3.recipe_agent.state import DialogueState
from agentic_recipe.recipe_agent_v3.recipe_agent.tools import Budget, ToolError, ToolRuntime

MENU = "有黄瓜、番茄和鸡蛋，不吃花生，两个人吃，推荐两道菜"


def test_draft_restore_undo_and_reference_by_active_id(store, tmp_path):
    state = DialogueState()
    result = run_turn(state, store, user_text=MENU)
    assert state.people == 2 and state.last_recipe_ids == [104, 106]
    assert result.menu[0]["matched"] == ["黄瓜", "鸡蛋"]
    assert result.menu[0]["missing"] == ["油", "盐"]
    run_turn(state, store, user_text="保留第一道，第二道换成番茄豆腐汤，也不要蒜")
    assert state.last_recipe_ids == [104, 107]
    path = tmp_path / "state.json"
    state.save(path)
    state = DialogueState.load(path)
    assert state.state_version == 2
    answer = run_turn(state, store, user_text="#107 哪一步加盐？")
    assert answer.evidence == [{"recipe_id": 107, "index_version": "demo-v1", "step_ids": [2]}]
    assert "第2步" in answer.raw
    assert store.calls["fts"] == 2
    assert run_turn(state, store, user_text="ID 106 的步骤").status == "clarify"
    assert run_turn(state, store, user_text="第三道换一个").status == "clarify"
    assert run_turn(state, store, user_text="撤销刚才的换菜").status == "ok"
    assert state.last_recipe_ids == [104, 106] and state.taboos == ["花生", "蒜"]
    assert state.used_recipe_ids == {104, 106, 107}
    assert not state.history


def test_undo_cannot_restore_a_newly_forbidden_recipe(store):
    state = DialogueState()
    run_turn(state, store, user_text="番茄炒蛋的做法")
    run_turn(state, store, user_text="换一个，也不要葱")
    result = run_turn(state, store, user_text="撤销")
    assert result.status == "clarify" and "葱" in result.raw
    assert state.last_recipe_ids == [106] and state.taboos == ["葱"]
    assert state.history[0]["last_recipe_ids"] == [105]
    run_turn(state, store, user_text="取消对葱的限制")
    assert run_turn(state, store, user_text="撤销").menu[0]["recipe_id"] == 105


def test_keep_conflict_and_ambiguous_followup(store):
    state = DialogueState()
    run_turn(state, store, user_text=MENU)
    assert run_turn(state, store, user_text="哪一步加盐？").status == "clarify"
    result = run_turn(state, store, user_text="保留第一道，第二道换一个，不吃鸡蛋")
    assert result.status == "clarify" and "第一道" in result.raw
    assert state.invalid_recipe_ids == [104, 106]
    assert not result.menu and "previous_menu_invalid" in result.warnings
    assert run_turn(state, store, user_text="第二道第几步放盐？").status == "clarify"
    assert run_turn(state, store, user_text="#104 第几步放盐？").status == "clarify"


def test_changed_index_never_resolves_old_positions(store):
    state = DialogueState()
    run_turn(state, store, user_text=MENU)
    store.index_version = "different"
    result = run_turn(state, store, user_text="第二道第几步放盐？")
    assert result.status == "clarify" and not result.evidence
    assert state.invalid_recipe_ids == [104, 106]


def test_context_trims_only_optional_history():
    state = DialogueState.from_json(
        {
            "taboos": ["蒜", "花生"],
            "pantry": [f"食材{i}" for i in range(60)],
            "last_recipe_ids": [102],
            "last_task_request": "问" * 1000,
            "pending_intent": "menu",
            "pending_request": "补" * 1000,
        }
    )
    ctx = router_context(state)
    assert all(word in ctx for word in ("蒜", "花生", "食材59", "102", "menu"))
    assert "食材0" not in ctx and ctx.count("问") == ctx.count("补") == 80
    assert state.state_version == 0 and len(state.pantry) == 60


@pytest.mark.parametrize(
    "tool,kw",
    [
        ("bad", {}),
        ("get_recipe", {"ids": [True]}),
        ("get_recipe", {"ids": []}),
        ("search_recipes", {"query": " ", "views": {"ingredient"}, "k": 3}),
        ("search_recipes", {"query": "a", "views": {"unknown"}, "k": 3}),
        ("search_recipes", {"query": "a", "views": {"ingredient"}, "k": True}),
        ("search_recipes", {"query": "a", "views": {"ingredient"}, "k": 81}),
    ],
)
def test_invalid_tools_do_not_touch_store(store, tool, kw):
    with pytest.raises(ToolError):
        ToolRuntime(store, Budget()).call(tool, **kw)
    assert not store.calls


@pytest.mark.parametrize("text", ["我有黄瓜，推荐一道菜", "番茄炒蛋怎么做"])
def test_untrusted_steps_never_reach_state_or_renderer(store, monkeypatch, text):
    search = store.search

    def altered(*args, **kwargs):
        hits = search(*args, **kwargs)
        for hit in hits:
            hit["steps"] = ["不在原文的步骤"]
        return hits

    monkeypatch.setattr(store, "search", altered)
    state = DialogueState()
    result = run_turn(state, store, user_text=text)
    assert result.status == "error" and result.warnings == ["source_mismatch"]
    assert not result.menu and not state.used_recipe_ids and not state.last_recipe_ids
    assert "不在原文" not in result.raw


def test_health_branch_rejects_untrusted_model_id_and_reason(store, monkeypatch):
    monkeypatch.setattr(agent, "llm_router", lambda *a, **kw: {"intent": "health"})
    monkeypatch.setattr(
        agent,
        "llm_select_recipes",
        lambda *a, **kw: {
            "selected": [{"recipe_id": 99999999, "reason": "invalid"}, {"recipe_id": 103, "reason": "fake"}]
        },
    )

    def hits(*args, **kwargs):
        return [{"recipe_id": 103, "dish": "姜醋黄瓜", **store.references([103])[103]}]

    monkeypatch.setattr(store, "search", hits)
    state = DialogueState(pantry=["黄瓜"])
    result = run_turn(state, store, object(), object(), user_text="想少油")
    assert result.menu[0]["recipe_id"] == 103
    assert "fake" not in result.raw and "invalid" not in result.raw
    assert result.trace["tools"][-1]["tool"] == "validate_menu"


def test_budget_failure_commits_constraints_only(store):
    state = DialogueState()
    result = run_turn(state, store, user_text=MENU, budget=Budget(max_calls=2))
    assert result.warnings == ["budget"] and result.trace["tool_calls"] == 2
    assert not state.last_recipe_ids and not state.used_recipe_ids
    assert state.taboos == ["花生"] and state.people == 2


def test_real_wait_is_bounded_even_if_the_backend_has_not_returned(store, monkeypatch):
    blocked, release, finished = Event(), Event(), Event()

    def slow(**kwargs):
        blocked.set()
        release.wait(2)
        finished.set()
        return []

    monkeypatch.setattr(store, "search", slow)
    state = DialogueState()
    try:
        result = run_turn(state, store, user_text=MENU, budget=Budget(timeout=0.05))
        assert blocked.is_set() and not finished.is_set()
        assert result.status == "error" and result.warnings == ["timeout"]
        assert [e["outcome"] for e in result.trace["tools"]] == ["timeout", "timeout"]
        assert state.taboos == ["花生"] and not state.used_recipe_ids
    finally:
        release.set()
    assert finished.wait(1)


def test_trace_is_redacted_and_reports_recovery(store):
    state = DialogueState()
    source = EvaluationSource(store, [], None, ["timeout"])
    result = run_turn(state, source, user_text="我有黄瓜，不能吃花生，推荐一道菜")
    trace = result.trace
    assert trace["state_diff"]["taboos"] == {"added": 1, "removed": 0}
    assert trace["filtered"] == [{"id": 101, "reason": "taboo"}]
    assert trace["tools"][0]["outcome"] == "timeout" and trace["tools"][1]["attempt"] == 2
    assert trace["model"] == dict(calls=0, input_tokens=0, output_tokens=0)
    assert trace["ms"] >= 0 and all(e["ms"] >= 0 for e in trace["tools"])
    assert not any(x in json.dumps(trace, ensure_ascii=False) for x in ("黄瓜", "花生", "不能吃", "query"))
