"""Grader and runner tests use deliberate bad answers, independent of live agent quality."""

import json
from copy import deepcopy

import pytest

from agentic_recipe.evals import runner
from agentic_recipe.evals.cases import SUITES, load_cases
from agentic_recipe.evals.graders import Observation, grade
from agentic_recipe.evals.source import EvaluationSource


@pytest.fixture
def dish():
    return {
        "recipe_id": 102,
        "name": "蒜香拍黄瓜",
        "ingredients": ["黄瓜", "蒜"],
        "steps": ["拍碎黄瓜拌入蒜末"],
    }


def observation(dish):
    return Observation(
        json.dumps({"dishes": [dish]}, ensure_ascii=False),
        {"last_recipe_ids": [102]},
        set(),
        intent="menu",
        events=[
            {
                "tool": "search_recipes",
                "query": "黄瓜",
                "views": ["ingredient"],
                "outcome": "ok",
                "ids": [101, 102, 103, 104],
            }
        ],
        evidence={102: deepcopy(dish)},
    )


def test_open_answer_allows_alternatives_but_not_empty_or_extra_ids(dish):
    expected = {"output": {"acceptable_recipe_ids": [102, 103, 104]}}
    obs = observation(dish)
    for rid in (102, 103, 104, 101):
        obs.state["last_recipe_ids"] = [rid]
        obs.raw = json.dumps({"dishes": [{**dish, "recipe_id": rid}]})
        assert bool(grade(expected, obs)) == (rid == 101)
    obs.raw = "没有找到"
    assert grade(expected, obs)[0].check == "acceptable_recipe_ids"
    obs.raw = json.dumps({"dishes": [dish, dish]})
    assert "duplicate_id" in {f.check for f in grade(expected, obs)}


@pytest.mark.parametrize(
    "change",
    [
        {"ingredients": ["黄瓜"]},
        {"name": "凉拌黄瓜"},
        {"steps": ["另写的步骤"]},
        {"recipe_id": 999},
    ],
)
def test_grader_verifies_actual_evidence(dish, change):
    obs = observation(dish)
    expected = {"output": {"require_evidence": True}}
    assert not grade(expected, obs)
    obs.raw = json.dumps({"dishes": [{**dish, **change}]})
    assert "evidence" in {f.stage for f in grade(expected, obs)}
    obs = observation(dish)
    obs.events[0]["ids"] = [103]
    assert grade(expected, obs)[0].check == "recipe_id"


def test_wrong_route_call_arguments_retrieval_and_constraints_are_separate(dish):
    obs = observation(dish)
    issues = grade(
        {
            "intent": "swap",
            "tools": {"views": ["how_to"], "query_equals": "姜"},
            "retrieval": {"all_of": [999]},
            "output": {"must_exclude": ["蒜"]},
        },
        obs,
    )
    assert {(f.stage, f.check) for f in issues} == {
        ("intent", "intent"),
        ("tools", "views"),
        ("tools", "query_equals"),
        ("retrieval", "all_of"),
        ("constraints", "must_exclude"),
    }
    obs.events = []
    assert grade({"retrieval": {"empty": True}}, obs)[0].check == "missing"


@pytest.mark.parametrize("raw", ['{"dishes":', '{"dishes":[null]}', '{"dishes":[{"recipe_id":true}]}'])
def test_corrupt_response_fails_without_crashing(raw):
    assert grade({}, Observation(raw, {}, set()))[0].stage == "output"


def test_fault_script_changes_only_the_instrumented_source(store):
    source = EvaluationSource(
        store, [], None, ["timeout", "unavailable", "empty", "malformed", "unknown_id"]
    )

    def search():
        return source.search("黄瓜", views={"ingredient"}, k=4)

    with pytest.raises(TimeoutError):
        search()
    with pytest.raises(ConnectionError):
        search()
    assert search() == []
    assert search() == [{"invalid_payload": True}]
    fake = search()[0]["recipe_id"]
    assert not source.references([fake])
    assert search()[0]["recipe_id"] == 101
    assert len(source.events) == 6
    assert store.calls["fts"] == 2


def run_case(cid, store):
    spec = load_cases(SUITES["phase2"])
    spec["cases"] = [case for case in spec["cases"] if case["id"] == cid]
    return runner.evaluate(spec, mode="fts", store=store)["cases"][0]


def test_unhandled_error_is_not_an_acceptable_empty_result(store, monkeypatch):
    def broken(state, source, *args, **kwargs):
        state.update_taboos(["葱"])
        source.search("土豆", views={"ingredient"}, k=4)

    monkeypatch.setattr(runner, "agent_step", broken)
    c = run_case("T08", store)
    turn = c["turns"][0]
    assert not c["passed"]
    assert turn["state"]["taboos"] == ["葱"]
    assert turn["retrieval_calls"] == 1 and turn["fts_calls"] == 0
    assert {"exception", "faults", "calls"}.issubset({i["check"] for i in turn["issues"]})


def test_recovery_must_come_from_agent(store, monkeypatch):
    def recovers(state, source, *args, **kwargs):
        for attempt in range(2):
            try:
                source.search("土豆丝", views={"how_to", "keyword"}, k=3)
            except TimeoutError:
                if attempt:
                    raise
            else:
                break
        state.last_recipe_ids = [108]
        state.used_recipe_ids.add(108)
        return json.dumps({"dishes": [{"recipe_id": 108, **source.references([108])[108]}]})

    monkeypatch.setattr(runner, "agent_step", recovers)
    case = run_case("T06", store)
    assert case["passed"]
    t = case["turns"][0]
    assert t["retrieval_calls"] == 2 and t["fts_calls"] == 1
    assert [e["outcome"] for e in t["events"]] == ["error", "ok"]


def test_interleaved_and_restored_sessions_are_replayed_independently(store):
    assert run_case("S14", store)["passed"]
    assert run_case("S16", store)["passed"]
    assert run_case("S17", store)["passed"]
