import json

import pytest

from agentic_recipe.evals import cli, runner
from agentic_recipe.evals.cases import SUITES, digest, load_cases
from agentic_recipe.evals.graders import Observation, grade


def test_record_and_replay_every_turn_without_live_retrieval(tmp_path, monkeypatch):
    tape = tmp_path / "tape.json"
    report = tmp_path / "report.json"
    args = ["--suite", "phase2", "--report", str(report)]
    assert cli.main([*args, "--record-candidates", str(tape)]) == 0
    live = json.loads(report.read_text(encoding="utf-8"))
    assert live["summary"]["passed_cases"] == 63 and live["summary"]["fts_calls"] > 0
    monkeypatch.setattr(cli, "runtime", lambda *_: pytest.fail("SQLite should not be opened"))
    offline = [*args, "--replay-candidates", str(tape)]
    assert cli.main(offline) == 0
    replay = json.loads(report.read_text(encoding="utf-8"))
    assert replay["config"]["candidate_source"] == "replay"
    assert replay["summary"]["fts_calls"] == 0 and replay["summary"]["passed_turns"] == 121
    assert [t["status"] for t in replay["traces"]["T13"]] == ["ok", "error"]
    case = next(c for c in replay["cases"] if c["id"] == "E02")
    assert case["turns"][1]["lookup_ids"] == [104, 106]
    with pytest.raises(SystemExit) as mismatch:
        cli.main([*offline, "--k", "1"])
    assert mismatch.value.code == 2

    data = json.loads(tape.read_text(encoding="utf-8"))
    data["turns"]["T06/1"]["calls"][0]["signature"] = "different"
    data["sha256"] = digest([data["turns"], data["refs"]])
    tape.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SystemExit) as changed:
        cli.main(offline)
    assert changed.value.code == 2


def test_explicit_lookup_cannot_satisfy_search_or_override_source():
    item = dict(name="菜", ingredients=["青菜"], steps=["切"])
    obs = Observation(
        json.dumps({"dishes": [{**item, "recipe_id": 1}]}),
        {"last_recipe_ids": [1]},
        set(),
        evidence={1: item},
        lookup_ids={1},
    )
    evidence = {"output": {"require_evidence": True}}
    assert not grade(evidence, obs)
    issues = grade({**evidence, "retrieval": {"all_of": [1]}}, obs)
    assert any(i.stage == "retrieval" for i in issues)
    obs.evidence[1] = {**item, "steps": ["原步骤不同"]}
    assert grade(evidence, obs)[0].check == "content"


def test_lookup_of_an_unseen_id_cannot_replace_a_search(store, monkeypatch):
    def shortcut(state, source, *args, on_intent, **kwargs):
        on_intent("replace")
        source.search("土豆", views={"ingredient"}, k=3)
        ref = source.lookup([102])[102]
        state.last_recipe_ids = [102]
        state.used_recipe_ids.add(102)
        return json.dumps({"dishes": [{"recipe_id": 102, **ref}]})

    monkeypatch.setattr(runner, "agent_step", shortcut)
    spec = load_cases(SUITES["phase2"])
    spec["cases"] = [c for c in spec["cases"] if c["id"] == "T01"]
    turn = runner.evaluate(spec, mode="fts", store=store)["cases"][0]["turns"][0]
    assert turn["lookup_ids"] == [102]
    assert any(i["stage"] == "evidence" and i["check"] == "recipe_id" for i in turn["issues"])
