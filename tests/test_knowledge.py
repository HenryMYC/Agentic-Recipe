"""Domain policy, source integrity, and pooled relevance evaluation."""

from contextlib import closing
from copy import deepcopy
import json
import os
from pathlib import Path
import sqlite3
import pytest

from agentic_recipe.knowledge.catalog import Catalog, build, dressing_steps, title_key, RULE_VERSION
from agentic_recipe.knowledge.constraints import decide
from agentic_recipe.RAG.corpus import build as index
from agentic_recipe.RAG.retrieval import CorpusStore
from agentic_recipe.recipe_agent_v3.recipe_agent.harness import run_turn
from agentic_recipe.recipe_agent_v3.recipe_agent.state import DialogueState
from agentic_recipe.recipe_agent_v3.recipe_agent.tools import Budget
from scripts import eval_constraints, eval_knowledge


@pytest.mark.parametrize("key,ingredient,expected", eval_constraints.CASES)
def test_constraint(key, ingredient, expected):
    assert decide(dict(ingredients=[ingredient]), [key]).status == expected


def test_constraint_regression():
    result = eval_constraints.compare()
    assert result["old_missed"] == 11 and result["old_overblocked"] == 4
    assert result["new_status_errors"] == 0


def test_specific_exception_and_separate_limits():
    ref = dict(ingredients=["虾仁"])
    allowed = {"海鲜": ["虾"]}
    assert decide(ref, ["海鲜"], allowed).status == "ALLOW"
    assert decide(ref, ["海鲜", "虾"], allowed).status == "REJECT"
    assert decide(dict(ingredients=["虾仁", "蟹"]), ["海鲜"], allowed).status == "REJECT"
    assert decide(dict(ingredients=["虾仁"]), ["海鲜"]).path == ("虾仁", "虾", "海鲜")
    assert decide(dict(ingredients=["复合酱料"], steps=["不放虾", "加蟹"]), ["海鲜"]).status == "REJECT"
    assert decide(dict(original_title="含花生"), ["花生"]).field == "title"
    assert decide(dict(steps=["撒入松子碎"]), ["松子"]).status == "REJECT"


@pytest.fixture()
def corpus(tmp_path):
    rows = [
        ("拍青瓜", "拍青瓜", "黄瓜", "拍碎"),
        ("拍黄瓜", "拍黄瓜", "黄瓜", "拍碎拌匀"),
        ("家常拍黄瓜", "家常拍黄瓜", "黄瓜", "拍碎拌香油"),
        ("凉拌黄瓜", "凉拌黄瓜", "2勺香醋", "加入香醋拌匀"),
        ("肉末豆腐", "肉末豆腐", "肉末", "倒入肉末"),
        ("凉拌白菜", "凉拌白菜", "白菜", "洗净"),
        ("拌面", "花生拌面", "面条", "煮开"),
        ("豆腐", "豆腐", "牛里脊", "切片"),
        ("自写例子", "自写例子", "测试配料甲", "装盘"),
        ("鸡蛋汤", "鸡蛋汤", "葱花", "撒上葱花即可"),
        ("清汤", "清汤", "香菜", "撒上香菜即可"),
    ]
    path = tmp_path / "demo.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(dict(dish=d, name=n, recipeIngredient=[f, "盐"], recipeInstructions=["备料", s]))
            for d, n, f, s in rows
        )
    )
    root = tmp_path / "db"
    kb = tmp_path / "kb"
    index(path, root)
    meta = build(root, kb)
    assert meta["counts"]["variant_candidates"] == 1
    with closing(CorpusStore(root, knowledge_dir=kb, suggestions=True)) as store:
        yield store, root, kb


def ask(store, q, state=None, **kwargs):
    return run_turn(state or DialogueState(), store, user_text=q, **kwargs)


def test_identity_preserves_original_evidence(corpus):
    store, root, kb = corpus
    assert title_key("拍青瓜") == title_key("拍黄瓜") != title_key("家常拍黄瓜")
    assert store.catalog.lookup("拍黄瓜") == [2, 1]
    assert store.catalog.lookup("拍青瓜") == [1, 2]
    assert store.catalog.lookup("手拍黄瓜") == [1, 2]
    assert store.catalog.lookup("家常拍黄瓜") == [3]
    result = ask(store, "拍黄瓜怎么做")
    assert result.evidence[0]["recipe_id"] == 2
    assert result.trace["knowledge_version"] == RULE_VERSION
    assert result.trace["tools"][0]["route"] == "entity"
    assert ask(store, "手拍黄瓜怎么做").evidence[0]["recipe_id"] == 1
    assert ask(store, "我不吃花生，拌面怎么做").status == "no_solution"
    with pytest.raises(sqlite3.OperationalError):
        store.catalog.db.execute("DELETE FROM recipe")
    with pytest.raises(FileExistsError):
        build(root, kb)


def test_wrong_catalog_fails_closed(corpus):
    store, root, kb = corpus
    with pytest.raises(ValueError):
        Catalog(kb, "other")
    with (kb / "knowledge.db").open("ab") as f:
        f.write(b"invalid")
    with pytest.raises(ValueError):
        CorpusStore(root, knowledge_dir=kb)


def test_unknown_excluded_and_trace_redacted(corpus):
    store, _, _ = corpus
    r = ask(store, "我不吃猪肉，肉末豆腐怎么做")
    assert r.status == "no_solution" and "核实" in r.raw and not r.menu
    assert r.trace["constraints"] == [
        dict(id=5, status="UNKNOWN", field="ingredients", rule="possible_source")
    ]
    assert "猪肉" not in str(r.trace["constraints"])
    assert ask(store, "我不吃猪肉，豆腐怎么做").status == "ok"


def test_confirm_version_and_recheck(corpus):
    store, _, _ = corpus
    for version, expected in [("old", "clarify"), (RULE_VERSION, "no_solution")]:
        st = DialogueState(taboos=["猪肉"])
        st.pending_search = dict(ids=[5], index_version=store.index_version, knowledge_version=version)
        r = ask(store, "1", st)
        assert r.status == expected and not r.menu and not st.pending_search


def test_verified_edit_and_resume(corpus):
    store, _, _ = corpus
    state = DialogueState()
    assert ask(store, "把香醋换成米醋", state).status == "clarify"
    r = ask(store, "凉拌黄瓜", state)
    assert r.status == "ok" and r.adaptation["changed_steps"] == [2]
    assert r.adaptation["ingredients"][0] == "2勺米醋" and "米醋" in r.adaptation["steps"][1]
    assert r.evidence[0]["kind"] == "original_before_edit"
    assert store.references([4])[4]["ingredients"][0] == "2勺香醋"
    assert [e["tool"] for e in r.trace["tools"]].count("get_substitution") == 2
    assert not state.taboos and not state.last_recipe_ids


@pytest.mark.parametrize(
    "q",
    ["凉拌黄瓜把香醋换成糖", "我对香醋过敏，凉拌黄瓜把香醋换成米醋", "我不吃米醋，凉拌黄瓜把香醋换成米醋"],
)
def test_edit_failure(corpus, q):
    r = ask(corpus[0], q)
    assert r.status == "no_solution" and not r.adaptation


def test_cannot_forge_edit(corpus, monkeypatch):
    store, _, _ = corpus
    ref = store.references([4])[4]
    ref["steps"][0] = "changed"
    assert store.catalog.patch(4, ref, "香醋", "米醋") is None
    q = "凉拌黄瓜把香醋换成米醋"
    assert not ask(store, q, budget=Budget(max_calls=3)).adaptation
    real = store.catalog.substitutions
    calls = []

    def forge(**kwargs):
        data = real(**kwargs)
        if not calls:
            data[4]["steps"][1] = "篡改"
        calls.append(True)
        return data

    monkeypatch.setattr(store.catalog, "substitutions", forge)
    r = ask(store, q)
    assert len(calls) == 2 and r.status == "error" and not r.adaptation and not r.evidence


@pytest.mark.parametrize(
    "step", ["加入香醋烧开", "不加香醋拌匀", "香醋", "倒入香醋或者用白醋", "倒入香醋后补香醋"]
)
def test_unsupported_step(step):
    assert not dressing_steps(dict(name="凉拌菜", ingredients=["香醋"], steps=[step]), "香醋")


def test_grading_is_separate_from_hard_checks():
    row = dict(ids=[1], issues=["0.retrieval.suggests"], asked=True)
    assert eval_knowledge.metrics(row, {"1": 3}) == (True, 1.0, True)
    assert not eval_knowledge.metrics(dict(row, issues=["1.output.status"]), {"1": 3})[2]
    assert not eval_knowledge.metrics(dict(row, asked=False), {"1": 3})[2]
    with pytest.raises(ValueError, match="unjudged"):
        eval_knowledge.metrics(row, {"2": 3})


def test_replay_fingerprints():
    report = json.loads(eval_knowledge.REPORT.read_text())
    assert report == eval_knowledge.summarize(report["results"])
    forged = deepcopy(report["results"])
    forged["knowledge"]["rows"]["X36-D-clarify-014"]["ids"] = [-1]
    with pytest.raises(ValueError):
        eval_knowledge.summarize(forged)


@pytest.mark.skipif(not os.getenv("RECIPE_TEST_KNOWLEDGE"), reason="requires private corpus and catalog")
def test_real_policy_replay():
    results = eval_knowledge.replay(
        Path(os.environ["RECIPE_TEST_CORPUS"]), Path(os.environ["RECIPE_TEST_KNOWLEDGE"])
    )
    assert eval_knowledge.summarize(results) == json.loads(eval_knowledge.REPORT.read_text())


def test_resume_only_known_titles_and_same_policy(corpus):
    store, _, _ = corpus
    st = DialogueState()
    ask(store, "把香醋换成米醋", st)
    assert ask(store, "我不吃花生", st).adaptation is None and "花生" in st.taboos
    ask(store, "把香醋换成米醋", st)
    st.pending_edit["knowledge_version"] = "stale"
    assert ask(store, "凉拌黄瓜", st).adaptation is None


@pytest.mark.skipif(not os.getenv("RECIPE_TEST_KNOWLEDGE"), reason="requires private corpus and catalog")
def test_every_materialized_substitution():
    manifest = json.loads(Path("docs/reports/phase3.8-catalog.json").read_text())
    with closing(
        CorpusStore(os.environ["RECIPE_TEST_CORPUS"], knowledge_dir=os.environ["RECIPE_TEST_KNOWLEDGE"])
    ) as store:
        rows = store.catalog.db.execute("SELECT rid,old,new FROM substitution").fetchall()
        assert len(rows) == manifest["counts"]["substitutions"]
        for rid, old, new in rows:
            state = DialogueState(last_recipe_ids=[rid], index_version=store.index_version)
            ref = store.references([rid])[rid]
            result = ask(store, f"把{old}换成{new}", state)
            assert result.status == "ok" and result.evidence[0]["recipe_id"] == rid
            assert old not in str(result.adaptation["steps"]) and old not in str(
                result.adaptation["ingredients"]
            )
            assert new in str(result.adaptation["steps"]) and new in str(result.adaptation["ingredients"])
            assert store.references([rid])[rid] == ref
            blocked = DialogueState(last_recipe_ids=[rid], index_version=store.index_version, taboos=[new])
            assert ask(store, f"把{old}换成{new}", blocked).status == "no_solution"


def test_instructions_preserve_historical_prompts():
    from agentic_recipe.recipe_agent_v3.recipe_agent.skills import instructions

    for name in ("recipe-search", "recipe-adaptation"):
        assert "知识库" not in instructions(name, detailed=True)
        assert "知识库" in instructions(name, knowledge=True)


def test_local_queue_references_and_refusal_to_overwrite(corpus, tmp_path):
    from scripts.knowledge_queue import export

    _, root, kb = corpus
    path = tmp_path / "terms.json"
    result = export(root, kb, path, 10)
    row = next(r for r in json.loads(path.read_text())["rows"] if r["term"] == "测试配料甲")
    assert result["terms"] >= 1 and row["frequency"] == 1 and row["decision"] is None
    assert row["sources"] == [dict(recipe_id=9, position=1, text="测试配料甲")]
    with pytest.raises(FileExistsError):
        export(root, kb, path, 10)


def test_garnish_user_constraints_and_source_allergy(corpus):
    store, _, _ = corpus
    r = ask(store, "鸡蛋汤把葱花换成香菜")
    assert r.adaptation["role"] == "garnish" and r.evidence[0]["step_ids"] == [2]
    assert ask(store, "我不吃葱，清汤把香菜换成葱花").status == "no_solution"
    assert ask(store, "我对葱过敏，鸡蛋汤把葱花换成香菜").status == "no_solution"
    assert ask(store, "我不吃芫荽，鸡蛋汤把葱花换成香菜").status == "no_solution"
