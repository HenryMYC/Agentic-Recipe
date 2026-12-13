import json
import sqlite3

import pytest

from agentic_recipe.recipe_agent_v3 import eval_retrieval
from agentic_recipe.recipe_agent_v3.recipe_agent.rag_store import RAGStore, fuse_ranks, retrieve_recipes


def test_sqlite_index_and_optional_vectors(store):
    assert store.conn.execute("SELECT COUNT(*) FROM recipes").fetchone()[0] == 24
    assert store.conn.execute("SELECT COUNT(*) FROM query_views").fetchone()[0] == 48
    assert store.index is store.embedder is None
    with pytest.raises(RuntimeError, match="FTS5"):
        store.vector_search("黄瓜", views={"ingredient"})


def test_same_dish_variants_and_exclusions(store):
    args = {"query": "番茄炒蛋", "views": ["how_to"]}

    def ids(**kwargs):
        return [c["recipe_id"] for c in retrieve_recipes(store, **args, **kwargs)]

    assert ids() == [105]
    assert ids(dedupe_dish=False) == [105, 106]
    assert ids(exclude_recipe_ids={105}, k=1) == [106]
    assert ids(exclude_recipe_ids={105, 106}) == []


def test_fts_handles_literals_and_missing_ingredients(store):
    assert store.fts_search("+++(((", views={"ingredient"}) == []
    assert store.fts_search('"OR" NOT *', views={"how_to"}) == []
    assert store.fts_search("黄瓜", views={"how_to"}) == []
    assert store.fts_search("鸭梨 黄瓜", views={"ingredient"}, k=1)
    assert store.fts_search("黄瓜", views=set()) == []


def test_empty_channel_contributes_no_phantom_score():
    assert fuse_ranks([], []) == []
    assert fuse_ranks([], [(42, 0.99)]) == [(42, 0.35)]
    assert fuse_ranks([(91, 0.88)], []) == [(91, 0.65)]
    result = fuse_ranks([(91, 0.9), (42, 0.2)], [(42, 0.4)])
    assert result[0][0] == 42 and result[0][1] == pytest.approx(0.35 + 0.65 / 2)


def test_legacy_retrieval_cli_can_run_fts_only(store, tmp_path, monkeypatch):
    db, output = tmp_path / "rag.db", tmp_path / "out.json"
    dest = sqlite3.connect(db)
    try:
        store.conn.backup(dest)
    finally:
        dest.close()
    monkeypatch.setattr(
        "sys.argv",
        [
            "eval_retrieval.py",
            "--mode",
            "qv",
            "--method",
            "fts",
            "--sample_per_view",
            "3",
            "--db_path",
            str(db),
            "--out_json",
            str(output),
        ],
    )
    assert eval_retrieval.main() == 0
    assert len(json.loads(output.read_text(encoding="utf-8"))["results"]) == 2


def test_missing_path_does_not_create_empty_db(tmp_path):
    path = tmp_path / "missing.db"
    with pytest.raises(FileNotFoundError):
        RAGStore(path)
    assert not path.exists()
