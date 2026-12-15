"""Check the data *and* the linter. Tests must never require a private holdout file."""

import json
from pathlib import Path

import pytest

from agentic_recipe.evals.cases import SUITES, check_catalog, load_cases, validate_case
from agentic_recipe.evals.runner import evaluate


@pytest.fixture
def case():
    return json.loads(SUITES["fts"].read_text(encoding="utf-8").splitlines()[0])


def write_cases(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return path


@pytest.mark.parametrize("suite,old", [("fixed", "dialogue"), ("fts", "fts")])
def test_migration_matches_every_recorded_turn(store, suite, old):
    examples = Path("docs/examples")
    original = load_cases(examples / f"{old}-cases.json")
    current = load_cases(SUITES[suite])
    snapshot = json.loads(Path(f"docs/reports/phase1-{suite}.json").read_text(encoding="utf-8"))
    assert original.get("candidates") == current.get("candidates")
    assert [c.get("pool") for c in original["cases"]] == [c.get("pool") for c in current["cases"]]
    for spec in (original, current):
        replay = evaluate(spec, mode=suite, store=store if suite == "fts" else None)
        assert len(snapshot["cases"]) == len(replay["cases"])
        for previous, now in zip(snapshot["cases"], replay["cases"], strict=True):
            assert (previous["id"], previous["goal"], previous["passed"]) == (
                now["id"],
                now["goal"],
                now["passed"],
            )
            for old_turn, new_turn in zip(previous["turns"], now["turns"], strict=True):
                # Phase 2 adds version and undo metadata. Compare every recorded Phase 1 field.
                recorded = {k: new_turn[k] for k in old_turn}
                recorded["state"] = {k: new_turn["state"][k] for k in old_turn["state"]}
                assert recorded == old_turn


def test_catalog_includes_both_gate_suites_and_separate_dev_data():
    counts = check_catalog()
    for key, size in [("fixed", 12), ("fts", 10), ("dev", 30)]:
        assert counts[str(SUITES[key])] == size
    for key, size in [("state", 20), ("tools", 15), ("intent", 15), ("e2e", 13)]:
        assert counts[str(SUITES["phase2"] / f"{key}.jsonl")] == size


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"intent": "typo"},
        {"state": {"pantery": ["面粉"]}},
        {"state": {"pending_slots": ["bad"]}},
        {"output": {"dish_count": True}},
        {"output": {"dish_count": -1}},
        {"output": {"recipe_ids": [99999]}},
        {"output": {"dish_count": 0, "fresh": True}},
        {"output": {"must_exclude": ["蒜"], "must_include": ["蒜"]}},
        {"output": {"dish_count": 2, "recipe_ids": [101]}},
        {"output": {"recipe_ids": [101], "acceptable_recipe_ids": [101, 102]}},
        {"output": {"acceptable_recipe_ids": []}},
        {"tools": {"required": ["search_recipes"], "max_calls": 0}},
        {"tools": {"required": ["unknown"]}},
        {"tools": {"min_calls": 3, "max_calls": 1}},
        {"retrieval": {"empty": True, "any_of": [102]}},
    ],
)
def test_reject_invalid_or_contradictory_expectations(case, bad):
    case["turns"][0]["expected"] = bad
    with pytest.raises(ValueError, match="F01"):
        validate_case(case)


@pytest.mark.parametrize(
    "changes",
    [
        {"case_id": " "},
        {"schema_version": "2.0"},
        {"split": "train"},
        {"dataset_version": "other"},
        {"pool": [101]},
        {"source": "fabricated_label"},
        {"unexpected": True},
        {"split": "holdout"},
    ],
)
def test_unknown_fields_modes_or_versions_are_not_silently_ignored(case, changes):
    with pytest.raises(ValueError):
        validate_case({**case, **changes})


def test_reject_duplicate_fields_and_mixed_versions(tmp_path, case):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"case_id":"a","case_id":"b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="重复字段"):
        load_cases(path)
    with pytest.raises(ValueError):
        load_cases(write_cases(path, case, {"id": "old", "turns": [{"user": "你好", "count": 0}]}))
    with pytest.raises(ValueError, match="不能混用"):
        load_cases(write_cases(path, case, {**case, "case_id": "B", "split": "dev"}))


def test_holdout_rejects_duplicate_dialogue_and_overlapping_groups(tmp_path, case):
    case["group_id"] = "group_a"
    write_cases(tmp_path / "regression" / "a.jsonl", case)
    other = {**case, "split": "holdout", "group_id": "group_b", "case_id": "B"}
    other["turns"][0]["user"] += " ！！"
    target = tmp_path / "holdout" / "b.jsonl"
    write_cases(target, other)
    with pytest.raises(ValueError, match="对话跨集合"):
        check_catalog(tmp_path)
    other["turns"][0]["user"] = "不会重复的另一种问法"
    other["group_id"] = "group_a"
    write_cases(target, other)
    with pytest.raises(ValueError, match="group_id"):
        check_catalog(tmp_path)
    other["group_id"] = "group_b"
    write_cases(target, other)
    assert sum(check_catalog(tmp_path).values()) == 2


def test_global_ids_and_directory_enforced(tmp_path, case):
    write_cases(tmp_path / "regression" / "a.jsonl", case)
    path = write_cases(tmp_path / "dev" / "b.jsonl", case)
    with pytest.raises(ValueError, match="split"):
        check_catalog(tmp_path)
    write_cases(path, {**case, "split": "dev"})
    with pytest.raises(ValueError, match="case_id"):
        check_catalog(tmp_path)
