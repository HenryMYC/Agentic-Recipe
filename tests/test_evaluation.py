import json
from pathlib import Path

import pytest

from agentic_recipe.evals.cases import SUITES
from agentic_recipe.recipe_agent_v3.eval_agent import compare_cases, evaluate, load_cases, main

EXAMPLES = Path(__file__).resolve().parents[1] / "docs/examples"
FIXED = load_cases(SUITES["fixed"])
FTS = load_cases(SUITES["fts"])


@pytest.mark.parametrize("case", FIXED["cases"], ids=lambda c: c["id"])
def test_fixed_regressions(case):
    report = evaluate({**FIXED, "cases": [case]}, mode="fixed")
    assert report["summary"]["failed_turns"] == 0, report
    assert report["summary"]["fts_calls"] == report["summary"]["vector_calls"] == 0
    last = report["cases"][0]["turns"][-1]
    # D06 has no safe unused cucumber recipe in this small pool. D08 has no matching pantry item.
    if case["id"] in {"D06", "D08"}:
        assert last["retrieval_calls"] and "没有用到" in last["result"]
    if case["id"] == "D07":
        assert last["result"]["dishes"][0]["recipe_id"] == 12


@pytest.mark.parametrize("case", FTS["cases"], ids=lambda c: c["id"])
def test_real_fts_cases(store, case):
    sql = []
    store.conn.set_trace_callback(sql.append)
    report = evaluate({"cases": [case]}, mode="fts", store=store)
    assert report["summary"]["failed_turns"] == 0, report
    queries = [q for q in sql if "query_views_fts MATCH" in q]
    assert len(queries) == report["summary"]["fts_calls"] > 0
    assert report["summary"]["vector_calls"] == 0
    for turn in report["cases"][0]["turns"]:
        if isinstance(turn["result"], str):
            continue
        for dish in turn["result"]["dishes"]:
            rid = dish["recipe_id"]
            source = store.fetch_recipes([rid])[rid]
            assert (dish["name"], dish["ingredients"], dish["steps"]) == (
                source.dish,
                source.ingredients,
                source.steps,
            )


def test_same_baseline_inputs_and_no_regressions():
    baseline = json.loads((EXAMPLES / "dialogue-baseline.json").read_text(encoding="utf-8"))
    current = evaluate(FIXED, mode="fixed")
    assert compare_cases(baseline, current) == {
        "baseline_passed": 6,
        "fixed": ["D05", "D06", "D07", "D08", "D09", "D12"],
        "regressions": [],
    }
    assert current["summary"]["cases"] == 12
    assert current["summary"]["turns"] == 17
    current["cases"][0]["turns"][0]["user"] = "改过的问题"
    with pytest.raises(ValueError, match="不一致"):
        compare_cases(baseline, current)


def test_reject_mixed_sources(store):
    with pytest.raises(ValueError, match="独立题单"):
        evaluate(FIXED, mode="fts", store=store)
    with pytest.raises(ValueError, match="candidates"):
        evaluate(FTS, mode="fixed")


def test_failures_are_counted_per_turn_and_reported_to_ci(tmp_path):
    case_path, report = tmp_path / "cases.jsonl", tmp_path / "results/report.json"
    case_path.write_text(
        json.dumps(
            {
                "case_id": "legacy",
                "init_state": {
                    "pending_slots": ["pantry"],
                    "pending_intent": "menu",
                    "pending_request": "推荐一道菜",
                },
                "turns": [
                    {
                        "user": "黄瓜",
                        "checks": {
                            "pending_slots_equals": [],
                            "min_retrieval_calls": 1,
                            "dish_count_equals": 1,
                        },
                    },
                    {"user": "换一个", "checks": {"no_retrieval": True, "dish_count_equals": 3}},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert main(["--mode", "fts", "--cases", str(case_path), "--report", str(report)]) == 1
    result = json.loads(report.read_text(encoding="utf-8"))
    assert not result["cases"][0]["turns"][0]["failures"]
    summary = result["summary"]
    assert summary["failed_turns"] == 1 and summary["failed_assertions"] == 2
    assert summary["pass_rate_turn"] == 0.5 and summary["pass_rate_case"] == 0.0


@pytest.mark.parametrize(
    "data",
    [
        [],
        [{"id": "x", "turns": []}],
        [{"turns": [{"user": "你好"}]}],
        [{"turns": [{"user": "你好", "count": 0}, {"user": "换一个", "misspelled": True}]}],
        [{"id": "x", "turns": [{"user": "你好", "count": 0}]}] * 2,
    ],
)
def test_invalid_cases_are_rejected(tmp_path, data):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_cases(path)


def test_candidate_limit_restricts_pool_before_filtering():
    case = next(case for case in FIXED["cases"] if case["id"] == "D05")
    result = evaluate({**FIXED, "cases": [case]}, mode="fixed", limit=1)
    assert result["summary"]["failed_turns"] == 1
    assert "忌口" in result["cases"][0]["turns"][0]["result"]


def test_replay_is_independent_of_other_cases_and_previous_calls(store):
    first = evaluate(FTS, mode="fts", store=store)
    reversed_set = {"cases": FTS["cases"][::-1]}
    second = evaluate(reversed_set, mode="fts", store=store)
    assert first["cases"] == second["cases"][::-1]
    assert first["summary"] == second["summary"]
