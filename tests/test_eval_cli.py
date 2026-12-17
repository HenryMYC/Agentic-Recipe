import json

import pytest

from agentic_recipe.evals.cli import main
from agentic_recipe.evals.reporter import diff_snapshot, snapshot


def test_strict_and_snapshot_gates_do_not_hide_failures(tmp_path):
    # Intentionally make a valid answer fail one extra assertion.
    cases = tmp_path / "wrong.jsonl"
    cases.write_text(
        json.dumps({"id": "broken", "turns": [{"user": "你好", "count": 1}]}), encoding="utf-8"
    )
    results, baseline, md = (tmp_path / name for name in ["result.json", "known.json", "result.md"])
    args = ["--mode", "fts", "--cases", str(cases), "--report", str(results), "--markdown", str(md)]
    assert main([*args, "--snapshot", str(baseline)]) == 1
    assert "broken" in md.read_text(encoding="utf-8")
    gate = [*args, "--gate", "no-regressions", "--baseline", str(baseline)]
    assert main(gate) == 0
    report = json.loads(results.read_text(encoding="utf-8"))
    assert report["gate"]["passed"] and report["summary"]["failed_turns"] == 1
    assert not report["cases"][0]["passed"]
    saved = snapshot(report)
    saved["failures"] = []
    baseline.write_text(json.dumps(saved), encoding="utf-8")
    assert main(gate) == 1
    assert "broken/1/output/dish_count" in md.read_text(encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main([*gate, "--k", "1"])
    assert error.value.code == 2


def test_new_failure_inside_an_already_failing_turn_is_detected():
    errors = [{"stage": "state", "check": "taboos"}]
    result = {
        "config": {"mode": "fixed"},
        "summary": {},
        "cases": [{"id": "C", "turns": [{"issues": errors}]}],
    }
    old = snapshot(result)
    errors.append({"stage": "constraints", "check": "must_exclude"})
    assert diff_snapshot(old, result)["regressions"] == ["C/1/constraints/must_exclude"]
    errors.clear()
    assert diff_snapshot(old, result) == {"fixed": ["C/1/state/taboos"], "regressions": []}


def test_phase2_policy_allows_only_pinned_errors(tmp_path, capsys):
    target = tmp_path / "result.json"
    assert (
        main(
            [
                "--suite",
                "phase2",
                "--gate",
                "no-regressions",
                "--baseline",
                "evals/baselines/phase2.json",
                "--report",
                str(target),
            ]
        )
        == 0
    )
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["summary"]["cases"] == 63
    assert not data["comparison"]["regressions"]
    assert data["summary"]["turns"] == 121
    assert "仅检查新增失败" in capsys.readouterr().out


def test_one_case_report(tmp_path):
    report = tmp_path / "result.json"
    assert main(["--suite", "phase2", "--case-id", "T04", "--report", str(report)]) == 0
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["summary"]["cases"] == 1
    t = result["cases"][0]["turns"][0]
    assert t["expected"]["retrieval"]["empty"]
    assert t["events"][0]["fault"] == "empty"
    assert t["retrieval_calls"] == 1 and t["fts_calls"] == 0


@pytest.mark.parametrize(
    "args",
    [
        ["--case-id", "MISSING"],
        ["--suite", "fts", "--mode", "fixed"],
        ["--gate", "no-regressions"],
    ],
)
def test_invalid_cli_options_fail_closed(args):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("kind", ["cases", "baseline"])
def test_inputs_cannot_be_used_as_output(tmp_path, kind):
    source = tmp_path / "cases.json"
    baseline = tmp_path / "baseline.json"
    source.write_text('[{"id":"t","turns":[{"user":"你好","count":0}]}]', encoding="utf-8")
    baseline.write_text('{"cases":[{"id":"t","turns":[{"user":"你好"}],"passed":true}]}', encoding="utf-8")
    dest = source if kind == "cases" else baseline
    before = dest.read_bytes()
    with pytest.raises(SystemExit) as error:
        main(["--mode", "fts", "--cases", str(source), "--baseline", str(baseline), "--report", str(dest)])
    assert error.value.code == 2
    assert dest.read_bytes() == before


@pytest.mark.parametrize(
    "args",
    [
        ["--suite", "fixed", "--agent-model", "unused"],
        ["--suite", "fts", "--record-candidates", "unused.json"],
        ["--suite", "fts", "--replay-candidates", "unused.json"],
    ],
)
def test_rule_only_runs_do_not_silently_ignore_model(args, monkeypatch, capsys):
    if "--agent-model" not in args:
        monkeypatch.setenv("RECIPE_AGENT_MODEL", "unused")
    with pytest.raises(SystemExit) as raised:
        main(args)
    assert raised.value.code == 2 and "不执行 MLX" in capsys.readouterr().err
