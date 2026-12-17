"""Re-score recorded model outputs on CPU without installing any model packages."""

from hashlib import sha256
import json
from pathlib import Path
import pytest

from scripts.ablate_skills import (
    ARMS,
    DATA,
    EXAMPLES,
    ROUTER,
    CHOICE,
    decide,
    grade,
    guide,
    next_chars,
    summarize,
)


@pytest.mark.parametrize(
    "name", ["phase3-free", "phase3-constrained", "phase3-fixed", "phase3-bounded", "phase3.8-bounded"]
)
def test_ablation_replay(name, store):
    mode = name.split("-")[-1]
    report = json.loads(Path(f"docs/reports/{name}.json").read_text(encoding="utf8"))
    assert report["mode"] == mode
    assert report["data_sha256"] == sha256(DATA.read_bytes()).hexdigest()
    prompt = ROUTER + CHOICE + guide("B", None) + (EXAMPLES if mode == "constrained" else "")
    assert sha256(prompt.encode()).hexdigest() == report["prompts_sha256"]
    cases = json.loads(DATA.read_text(encoding="utf8"))
    assert len({c["id"] for c in cases}) == len(cases) == 28
    for arm in ARMS:
        rows = report["rows"][arm]
        for case, row in zip(cases, rows, strict=True):

            def cached(prompt, limit, counts, row=row, **kwargs):
                counts["calls"] += 1
                if limit == 4:
                    return row["route"]
                return json.dumps(row["ids"])

            observed = decide(case["text"], case["avoid"], arm, store, cached, mode)
            assert row["id"] == case["id"]
            for key in ("route", "ids", "reason", "missing", "tools", "calls"):
                assert observed[key] == row[key], (mode, arm, row["id"], key)
            assert row["passed"] == grade(observed, case["expected"])
            assert row["correct_route"] == (observed["route"] == case["expected"]["route"])
        assert summarize(rows) == report["summary"][arm]


def test_bounded_decoder_permits_abstention_and_no_duplicate_ids():
    ids = ["105", "106", "119"]
    assert next_chars("", ids, 2) == "1]"
    assert next_chars("10", ids, 2) == "56"
    assert next_chars("105", ids, 2) == ","
    assert next_chars("105,10", ids, 2) == "6"
    assert next_chars("105,106", ids, 2) == "]"
    assert next_chars("", ids, 4) == "]"


@pytest.mark.parametrize("model", ["0.6b", "4b"])
def test_gated_replay(model, store):
    report = json.loads(Path(f"docs/reports/phase3.8-gated-{model}.json").read_text())
    actual = []
    for case, row in zip(json.loads(DATA.read_text()), report["rows"], strict=True):

        def cached(prompt, limit, counts, row=row, **kwargs):
            assert limit == 30 and row["calls"] == 1
            counts["calls"] += 1
            actual.append(row["id"])
            return json.dumps(row["ids"])

        observed = decide(case["text"], case["avoid"], "D", store, cached, "gated")
        assert case["id"] == row["id"]
        for key in ("route", "ids", "reason", "missing", "tools", "calls"):
            assert observed[key] == row[key]
        assert row["correct_route"] == (observed["route"] == case["expected"]["route"])
        assert row["passed"] == grade(observed, case["expected"])
    assert len(actual) == sum(r["calls"] for r in report["rows"])
    assert summarize(report["rows"]) == report["summary"]


def test_feasibility_cannot_swallow_tool_error(store, monkeypatch):
    def fail(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr("scripts.ablate_skills.advice", fail)
    with pytest.raises(TimeoutError):
        decide("蒜香拍黄瓜怎么做", ["蒜"], "D", store, fail, "gated")
