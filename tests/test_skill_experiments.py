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


@pytest.mark.parametrize("mode", ["free", "constrained", "fixed", "bounded"])
def test_ablation_replay(mode, store):
    report = json.loads(Path(f"docs/reports/phase3-{mode}.json").read_text(encoding="utf8"))
    assert report["mode"] == mode
    assert report["data_sha256"] == sha256(DATA.read_bytes()).hexdigest()
    prompt = ROUTER + CHOICE + guide("B", None) + (EXAMPLES if mode == "constrained" else "")
    assert sha256(prompt.encode()).hexdigest() == report["prompts_sha256"]
    cases = json.loads(DATA.read_text(encoding="utf8"))
    assert len({c["id"] for c in cases}) == len(cases) == 28
    for arm in ARMS:
        rows = report["rows"][arm]
        for case, row in zip(cases, rows, strict=True):

            def cached(prompt, limit, counts, **kwargs):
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
