"""Build the small, self-contained SQLite index from original examples."""

import json
import sqlite3
from importlib.resources import files

from agentic_recipe.RAG.sqlite_schema import create_schema
from .food_filter import canonical_food
from .rag_store import RAGStore


def build_demo_store() -> RAGStore:
    raw = files(__package__).joinpath("demo_recipes.json").read_text(encoding="utf-8")
    records = json.loads(raw)
    store = RAGStore(":memory:")
    db = store.conn
    try:
        create_schema(db)
        with db:
            for item in records:
                rid = item["id"]
                dish = item.get("dish", item["name"])
                db.execute(
                    """INSERT INTO recipes (recipe_id, dish, name, ingredients_json, instructions_json)
                       VALUES (?, ?, ?, ?, ?)""",
                    (rid, dish, item["name"], json.dumps(item["ingredients"]), json.dumps(item["steps"])),
                )
                # FTS5's default tokenizer expects explicit boundaries between Chinese terms.
                ingredients = " ".join(canonical_food(x) for x in item["ingredients"])
                names = " ".join(dict.fromkeys([dish, item["name"], *item.get("aliases", [])]))
                db.executemany(
                    "INSERT INTO query_views (recipe_id, dish, view, query) VALUES (?, ?, ?, ?)",
                    [(rid, dish, "ingredient", ingredients), (rid, dish, "how_to", names)],
                )
            db.execute("INSERT INTO query_views_fts(query_views_fts) VALUES ('rebuild')")
    except sqlite3.OperationalError as exc:
        store.close()
        if "no such module: fts5" in str(exc).lower():
            raise RuntimeError("本机 Python 的 SQLite 未启用 FTS5，请改用支持 FTS5 的 Python。") from exc
        raise
    return store
