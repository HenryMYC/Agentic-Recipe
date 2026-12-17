"""Small, authored JSONL fixtures exercise the real corpus path in CPU CI."""

import asyncio
import json
import os
import sqlite3
from contextlib import closing

import pytest
from httpx import ASGITransport, AsyncClient

from agentic_recipe.ingredients import ingredient
from agentic_recipe.RAG.corpus import build, file_hash
from agentic_recipe.RAG.retrieval import CorpusStore, verify_index
from agentic_recipe.RAG.vectors import TEMPLATE, passage
from agentic_recipe.recipe_agent_v3.main import main
from agentic_recipe.recipe_agent_v3.recipe_agent.api import create_app
from agentic_recipe.recipe_agent_v3.recipe_agent.food_filter import (
    candidate_violates_taboos,
)
from agentic_recipe.recipe_agent_v3.recipe_agent.harness import run_turn
from agentic_recipe.recipe_agent_v3.recipe_agent.memory_store import MemoryStore
from agentic_recipe.recipe_agent_v3.recipe_agent.state import DialogueState
from scripts import eval_corpus
from scripts.fetch_corpus import check


def recipe(dish="番茄炒蛋", foods=None, step="加入葱花"):
    return dict(
        dish=dish,
        name=dish,
        recipeIngredient=foods or ["1个西红柿", "2个鸡蛋"],
        recipeInstructions=["洗净食材", step],
        author="should not be indexed",
    )


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "example.json"
    rows = [
        recipe("Unknown"),
        recipe(),
        recipe(),
        recipe(step="盛出"),
        recipe("土豆丝", ["半斤洋芋"], "翻炒"),
        recipe("广告", step="关注我"),
        recipe("不完整", step=""),
        recipe("过长", step="a" * 1001),
        None,
    ]
    path.write_text("bad json\n" + "".join(json.dumps(x) + "\n" for x in rows))
    return path


@pytest.fixture
def corpus(tmp_path, source):
    root = tmp_path / "index"
    build(source, root)
    return root


def test_stream_audit_and_stable_selection(corpus, source, tmp_path):
    manifest = json.loads((corpus / "manifest.json").read_text())
    assert manifest["counts"] == dict(
        lines=10,
        unmapped=1,
        invalid_json=1,
        invalid=1,
        duplicate=1,
        promotion=1,
        over_limit=1,
        incomplete=1,
        unique_valid=3,
    )
    assert (manifest["recipes"], manifest["dishes"], manifest["views"]) == (3, 2, 6)
    assert manifest == build(source, tmp_path / "copy", expected=file_hash(source))
    capped = build(source, tmp_path / "single", 1)
    assert capped["recipes"] == 2 and capped["version"] != manifest["version"]
    with closing(CorpusStore(tmp_path / "single")) as store:
        assert set(store.fetch_recipes([3, 5, 6])) == {3, 6}
        with pytest.raises(sqlite3.OperationalError):
            store.conn.execute("DELETE FROM recipes")
    assert b"should not be indexed" not in (corpus / "rag.db").read_bytes()


def test_fail_closed_on_wrong_assets(corpus, source, tmp_path):
    with pytest.raises(FileExistsError):
        build(source, corpus)
    with pytest.raises(ValueError, match="checksum"):
        build(source, tmp_path / "bad", expected="00")
    assert not (tmp_path / "bad").exists()
    with pytest.raises(ValueError, match="checksum"):
        check(source, {"size": source.stat().st_size, "sha256": "00"})
    with pytest.raises(ValueError, match="positive"):
        build(source, tmp_path / "bad", cap=0)
    with pytest.raises(FileNotFoundError):
        CorpusStore(tmp_path / "missing")
    (corpus / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        CorpusStore(corpus)


@pytest.mark.parametrize(
    "raw,clean",
    [
        ("五花肉", "五花肉"),
        ("三文鱼", "三文鱼"),
        ("2个（一人份）西红柿", "番茄"),
        ("（可选）香菜", "香菜"),
        ("一小勺盐", "盐"),
        ("２００g马铃薯", "土豆"),
        ("2片五花肉", "五花肉"),
        ("少许大蒜", "蒜"),
    ],
)
def test_food_normalization(raw, clean):
    assert ingredient(raw) == clean


def test_title_guards_and_sparse_ids(corpus):
    with closing(CorpusStore(corpus)) as store:
        assert store.rank("马铃薯", "ingredient", "raw") == []
        assert store.rank("马铃薯", "ingredient", "chinese")[0][0] == 6
        assert store.rank("西红柿炒鸡蛋", "how_to", "chinese")
        assert store.rank('+++ OR "', "how_to", "chinese") == []
        assert store.search("健康", views={"health", "how_to"}, k=3) == []
        assert store.search("番茄炒虾", views={"how_to"}, k=5) == []
        assert store.search("番茄炒蛋", views={"how_to"}, k=0) == []
        hits = store.search("番茄炒蛋怎么做", views={"how_to"}, k=3)
        assert [h["qv_id"] for h in hits] == [31, 51]
        assert hits[0]["ingredients"] == ["1个西红柿", "2个鸡蛋"]
        assert store.references([3])[3]["steps"][-1] == "加入葱花"
        assert candidate_violates_taboos(store.references([6])[6], ["马铃薯"])[0]
        with pytest.raises(RuntimeError, match="FAISS"):
            store.vector_search("鸡蛋", views={"ingredient"})


def test_harness_filters_before_dedup_and_preserves_source(corpus, capsys):
    assert (
        main(
            [
                "--corpus-dir",
                str(corpus),
                "--json",
                "-q",
                "我不吃葱，西红柿炒鸡蛋怎么做？",
                "-q",
                "番茄炒蛋去掉葱",
                "-q",
                "我不吃鸡蛋，番茄炒蛋怎么做",
            ]
        )
        == 0
    )
    result, edit, blocked = map(json.loads, capsys.readouterr().out.splitlines())
    assert result["evidence"] == [
        dict(
            recipe_id=5,
            step_ids=[1, 2],
            index_version=json.loads((corpus / "manifest.json").read_text())["version"],
        )
    ]
    assert result["dishes"][0]["steps"] == ["洗净食材", "盛出"]
    assert edit["status"] == blocked["status"] == "no_solution"
    assert not blocked["menu"]


@pytest.mark.parametrize("planner", ["greedy", "beam", "exact"])
def test_resume_plan_and_missing_ingredients(corpus, capsys, planner):
    main(
        [
            "--mode",
            "corpus",
            "--corpus-dir",
            str(corpus),
            "--planner",
            planner,
            "--json",
            "-q",
            "推荐一道菜",
            "-q",
            "我有番茄和鸡蛋",
        ]
    )
    first, last = map(json.loads, capsys.readouterr().out.splitlines())
    assert first["status"] == "clarify" and last["status"] == "ok"
    assert last["menu"][0]["matched"] == ["1个西红柿", "2个鸡蛋"]
    assert last["menu"][0]["missing"] == []


def test_api_and_cli_modes(corpus, monkeypatch):
    for key in (
        "RECIPE_MEMORY_DB",
        "RECIPE_USER_TOKENS",
        "EMB_MODEL",
        "DB_PATH",
        "MODEL_PATH",
        "FAISS_PATH",
        "META_PATH",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RECIPE_MODE", "corpus")
    monkeypatch.setenv("RECIPE_CORPUS_DIR", str(corpus))
    monkeypatch.setenv("RECIPE_RETRIEVER", "chinese")

    async def check_api():
        app = create_app()
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            info = (await client.get("/health")).json()
            assert info["mode"] == "corpus" and info["retriever"] == "chinese"
            answer = (await client.post("/chat", json={"text": "马铃薯丝怎么做"})).json()
            assert answer["evidence"][0]["index_version"] == info["index_version"]
            assert answer["menu"][0]["recipe_id"] == 6

    asyncio.run(check_api())
    with pytest.raises(SystemExit):
        main(["--mode", "fts", "--corpus-dir", str(corpus)])
    with pytest.raises(SystemExit):
        main(["--mode", "corpus", "--db-path", "other"])


def test_vector_identity_and_reranking(corpus, monkeypatch):
    meta = dict(corpus="v", encoder="e", sha256="f", dimension=2, count=3, template=TEMPLATE)

    def verify(ids, encoder="e"):
        verify_index(meta, dict(version="v", recipes=3), encoder, "f", 2, ids, [3, 5, 6])

    verify([5, 6, 3])
    for ids in ([1, 2, 3], [3, 3, 6], [3, 5], [3, 5, 6, 6]):
        with pytest.raises(ValueError):
            verify(ids)
    with pytest.raises(ValueError):
        verify([3, 5, 6], "wrong")
    with closing(CorpusStore(corpus)) as store:
        monkeypatch.setattr(store, "dense", lambda q, k: [(6, 0.8), (3, 0.5)])
        assert store.vector_search("鸡蛋", views={"ingredient"}) == [(62, 0.8), (32, 0.5)]
        assert store.rank("不存在", "how_to", "hybrid")[0] == (6, 0.65)

        class Scorer:
            def run(self, texts, query):
                assert query == "番茄" and texts[1] == passage("土豆丝", ["半斤洋芋"])
                return [1, -2, 1]

        store.cross = Scorer()
        assert [i for i, _ in store.rank("番茄", "how_to", "rerank")] == [3, 5, 6]


def test_experiment_cpu_rescore(corpus):
    report = eval_corpus.evaluate(corpus, False, "cpu")
    assert report["summary"]["chinese"]["all"]["n"] == 64
    with closing(CorpusStore(corpus)) as store:
        eval_corpus.verify(report, store)
        report["rows"]["chinese"]["exact-01"]["first"] = 99
        with pytest.raises(ValueError):
            eval_corpus.verify(report, store)


@pytest.fixture(scope="module", params=["fixture"] + (["local"] if os.getenv("RECIPE_TEST_CORPUS") else []))
def integration_store(request, tmp_path_factory):
    if request.param == "fixture":
        tmp = tmp_path_factory.mktemp("agent")
        source = tmp / "data.jsonl"
        source.write_text(
            "\n".join(
                json.dumps(r)
                for r in [recipe(), recipe(step="盛出"), recipe("番茄汤", ["1个番茄", "清水"], "煮汤")]
            )
        )
        root = tmp / "corpus"
        build(source, root)
    else:
        root = os.environ["RECIPE_TEST_CORPUS"]
    with closing(CorpusStore(root)) as store:
        yield store


def test_personal_memory_on_corpus(integration_store):
    store = integration_store
    with closing(MemoryStore(":memory:")) as db:

        def ask(who, text):
            return run_turn(DialogueState(), store, user_text=text, user_memory=db.user(who))

        ask("A", "我对鸡蛋过敏")
        assert ask("A", "番茄炒蛋怎么做").status == "no_solution"
        answer = ask("B", "番茄炒蛋怎么做")
        assert answer.status == "ok" and answer.evidence[0]["index_version"] == store.index_version
        answer = ask("B", "我不吃葱，番茄炒蛋怎么做")
        assert answer.status == "ok"
        ref = store.references([answer.menu[0]["recipe_id"]])
        assert "葱" not in str(ref)
        assert ask("B", "番茄炒蛋去掉葱").status == "no_solution"
        assert ask("B", "虚构不存在的番茄炒蛋怎么做").status == "no_solution"


@pytest.mark.parametrize("planner", ["greedy", "beam", "exact"])
def test_multi_turn_corpus_menu(integration_store, planner):
    state = DialogueState()

    def ask(text):
        return run_turn(state, integration_store, user_text=text, planner=planner)

    assert ask("推荐两道菜").status == "clarify"
    result = ask("我有番茄和鸡蛋，不吃葱")
    assert result.status == "ok" and len(result.menu) == 2
    assert len({row["name"] for row in result.menu}) == 2
    ids = [row["recipe_id"] for row in result.menu]
    assert [e["recipe_id"] for e in result.evidence] == ids
    assert "葱" not in str(integration_store.references(ids))
    follow = ask("第二道菜第一步是什么")
    assert follow.evidence[0]["recipe_id"] == ids[1]
