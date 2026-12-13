"""Common SQLite schema for the demo and the offline view index builder."""

import sqlite3


def create_schema(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    # 更快的写入
    cur.execute("PRAGMA journal_mode=WAL;")
    cur.execute("PRAGMA synchronous=NORMAL;")
    cur.execute("PRAGMA temp_store=MEMORY;")

    cur.execute("""
    CREATE TABLE IF NOT EXISTS recipes (
        recipe_id INTEGER PRIMARY KEY,
        dish TEXT,
        name TEXT,
        author TEXT,
        keywords_json TEXT,
        description TEXT,
        ingredients_json TEXT,
        instructions_json TEXT,
        tags_json TEXT,
        method TEXT,
        score REAL,
        rag_text TEXT
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS query_views (
        qv_id INTEGER PRIMARY KEY,
        recipe_id INTEGER,
        dish TEXT,
        view TEXT,
        query TEXT
    );
    """)

    # 关键词召回：FTS5（SQLite 自带；如果你的 Python/SQLite 没编译 FTS5，会在这里报错）
    cur.execute("""
    CREATE VIRTUAL TABLE IF NOT EXISTS query_views_fts
    USING fts5(query, dish, view, content='query_views', content_rowid='qv_id');
    """)

    cur.execute("CREATE INDEX IF NOT EXISTS idx_qv_recipe_id ON query_views(recipe_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_recipe_dish ON recipes(dish);")
    conn.commit()
