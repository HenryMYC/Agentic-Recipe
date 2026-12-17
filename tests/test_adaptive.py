"""Network-free routing, consent, state and real-corpus grader contracts."""

import json
from contextlib import closing
from datetime import date
from pathlib import Path

import pytest

from agentic_recipe.evals.cases import load_cases
from agentic_recipe.evals.cli import main
from agentic_recipe.evals.runner import evaluate
from agentic_recipe.RAG.corpus import build
from agentic_recipe.RAG.retrieval import CorpusStore
from agentic_recipe.recipe_agent_v3.recipe_agent.harness import run_turn
from agentic_recipe.recipe_agent_v3.recipe_agent.state import DialogueState
from agentic_recipe.recipe_agent_v3.recipe_agent.memory_store import MemoryStore
from scripts import ablate_corpus, eval_corpus


@pytest.fixture
def adaptive(tmp_path, monkeypatch):
    p = tmp_path / "data.jsonl"

    def row(dish, extra):
        return json.dumps(
            dict(
                dish=dish,
                name=dish,
                recipeIngredient=["可乐", "鸡翅", extra],
                recipeInstructions=[f"加{extra}"] + [str(i) for i in range(10)],
            )
        )

    p.write_text("\n".join([row("可乐鸡翅", "花生"), row("可乐鸡翅", "盐"), row("可乐鸡翅根", "生姜")]))
    root = tmp_path / "db"
    build(p, root)
    with closing(CorpusStore(root)) as store:

        def dense(query, k):
            store.calls["vector"] += 1
            return [(3, 0.96), (1, 0.89), (2, 0.86)]

        monkeypatch.setattr(store, "dense", dense)
        store.method = "adaptive"
        store.allow_suggestions = True
        yield store


def test_routing_requires_no_model_calls_for_exact_or_inventory(adaptive):
    assert adaptive.adaptive("可乐鸡翅", "how_to", 5)[1] == "exact"
    assert adaptive.adaptive("可乐 鸡翅", "ingredient", 20)[1] == "inventory"
    assert adaptive.adaptive("???", "how_to", 2) == ([], "empty")
    assert adaptive.calls["vector"] == 0
    hits, route = adaptive.adaptive("用可乐焖的鸡翅", "how_to", 2)
    assert route == "semantic" and len(hits) == 2 and adaptive.calls["vector"] == 1
    assert hits[0][0] in (1, 2)
    assert adaptive.search("可乐鸡块", views={"how_to"}, k=2).suggestions == []


def ask(state, store, text):
    return run_turn(state, store, user_text=text)


def test_confirmation_filters_before_dedup_and_survives_snapshot(adaptive):
    state = DialogueState()
    result = ask(state, adaptive, "我不吃花生，用可乐焖的鸡翅怎么做")
    assert result.status == "clarify" and not result.menu and not result.evidence
    assert "1. 可乐鸡翅" in result.raw and not state.last_recipe_ids and not state.used_recipe_ids
    assert state.pending_search["ids"] == [2, 3]
    event = result.trace["tools"][0]
    assert event["route"] == "semantic" and event["ids"] == []
    assert "可乐" not in json.dumps(result.trace, ensure_ascii=False)
    state = DialogueState.from_json(state.to_json())
    assert ask(state, adaptive, "9").status == "clarify" and state.pending_search
    selected = ask(state, adaptive, "第一个")
    assert selected.status == "ok" and selected.menu[0]["recipe_id"] == 2
    assert selected.evidence[0]["index_version"] == adaptive.index_version
    assert not state.pending_search and state.last_recipe_ids == [2]
    assert ask(state, adaptive, "第一道第一步是什么").evidence[0]["step_ids"] == [1]
    assert adaptive.calls["vector"] == 1


@pytest.mark.parametrize("action", ["取消", "换个任务", "stale", "blocked", "error"])
def test_pending_cannot_commit_wrong_choice(adaptive, action, monkeypatch):
    state = DialogueState()
    ask(state, adaptive, "可乐鸡翅怎么做")
    active = state.last_recipe_ids.copy()
    assert ask(state, adaptive, "用可乐焖的鸡翅怎么做").status == "clarify"
    if action == "stale":
        state.pending_search["index_version"] = "old"
    if action == "blocked":
        # A source change after displaying choices may not bypass the final validation.
        state.pending_search["ids"] = [1]
        ref = adaptive.references([1])[1]
        ref["ingredients"] = ["花生"]
        monkeypatch.setattr(adaptive, "references", lambda ids: {i: ref for i in ids})
        state.meal_facts = [dict(entity="花生", category="avoid", scope="meal", source="rule")]
    if action == "error":
        monkeypatch.setattr(adaptive, "references", lambda ids: {})
    result = ask(state, adaptive, action if action in ("取消", "换个任务") else "1")
    assert not result.menu and state.last_recipe_ids == active
    assert (
        result.status
        == {
            "stale": "clarify",
            "blocked": "no_solution",
            "error": "error",
            "取消": "ok",
            "换个任务": "clarify",
        }[action]
    )
    assert not state.pending_search


def test_rejected_names_are_never_suggested(adaptive):
    result = ask(DialogueState(), adaptive, "我对鸡翅过敏，用可乐焖的鸡翅怎么做")
    assert result.status == "no_solution" and "可乐鸡翅" not in result.raw


def test_corpus_schema_index_and_grading(adaptive, tmp_path):
    cases = load_cases(ablate_corpus.CASES)
    with pytest.raises(ValueError, match="指纹"):
        evaluate(cases, mode="corpus", store=adaptive)
    item = json.loads(ablate_corpus.CASES.read_text(encoding="utf8"))[0]
    item.update(
        dataset_version=adaptive.index_version,
        turns=[
            dict(
                user="可乐鸡翅怎么做",
                expected=dict(
                    status="ok", output=dict(dish_count=1, require_evidence=True, covers=["可乐", "鸡翅"])
                ),
            ),
            dict(user="第一道第一步是什么", expected=dict(status="ok", output=dict(step_source=[1, 1]))),
        ],
    )
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([item]))
    args = [
        "--cases",
        str(path),
        "--corpus-dir",
        str(tmp_path / "db"),
        "--report",
        str(tmp_path / "report.json"),
    ]
    assert main(args) == 0
    spec = load_cases(path)
    one, two = spec["cases"][0]["turns"]
    one["expected"]["output"]["covers"] = ["猪肉"]
    two["expected"]["output"]["step_source"] = [1, 2]
    report = evaluate(spec, mode="corpus", store=adaptive)
    assert report["summary"]["failed_turns"] == 2


def test_frozen_dev_reports_and_disjoint_draft_manifest():
    routing = json.loads(Path("docs/reports/phase3.6-routing.json").read_text())
    eval_corpus.verify(routing)
    report = json.loads(Path("docs/reports/phase3.6-agent.json").read_text())
    ablate_corpus.validate(report)
    manifest = json.loads(Path("docs/reports/phase3.6-candidates.json").read_text())
    assert report["version"] == manifest["index_version"] == routing["corpus"]["version"]
    assert report["cases_sha256"] == manifest["dev_sha256"]
    assert report["vector_index"] == routing["vectors"]
    assert manifest["status"] == "pending_independent_review" and manifest["reviewer"] is None
    assert manifest["counts"] == {"dish": 100, "menu": 100, "multi": 50}
    report["results"]["adaptive"]["X36-D-dish-001"][0]["ids"] = []
    with pytest.raises(ValueError):
        ablate_corpus.validate(report)


def test_delayed_number_checks_new_profile_against_original_date(adaptive):
    today = date(2026, 12, 31)
    with closing(MemoryStore(":memory:")) as db:
        options = {"day": today, "user_memory": db.user("alice")}
        st = DialogueState()
        run_turn(st, adaptive, user_text="明天用可乐焖的鸡翅怎么做", **options)
        assert st.pending_search["ids"][0] == 1
        st = DialogueState.from_json(st.to_json())
        run_turn(st, adaptive, user_text="9", **options)
        assert st.pending_search["target_date"] == "2027-01-01"
        run_turn(DialogueState(), adaptive, user_text="明天不吃花生", **options)
        result = run_turn(st, adaptive, user_text="1", **options)
        assert result.status == "no_solution" and not result.evidence
        assert not st.pending_search and not st.last_recipe_ids


def test_transient_lookup_error_keeps_the_selection_for_retry(adaptive, monkeypatch):
    st = DialogueState()
    ask(st, adaptive, "用可乐焖的鸡翅怎么做")
    pending = st.pending_search

    def timeout(*args, **kwargs):
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(adaptive, "references", timeout)
        assert ask(st, adaptive, "1").status == "error"
    assert st.pending_search == pending and not st.last_recipe_ids
    assert ask(st, adaptive, "1").menu[0]["recipe_id"] == pending["ids"][0]
    assert not st.pending_search and adaptive.calls["vector"] == 1
