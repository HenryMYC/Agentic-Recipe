# -*- coding: utf-8 -*-
"""
build_rag_index_sqlite_faiss.py

把 build_rag_views_v2.py 生成的：
  - recipes_store.jsonl
  - query_views.jsonl
写入 SQLite（用于存储/关键词检索），并对 query_views 建 FAISS 向量索引（用于语义召回）。

✅ 适用：Windows / Linux
- Windows 安装 FAISS：pip install faiss-cpu
- Linux(有GPU) 可选：pip install faiss-gpu (看你环境/驱动)

用法（默认读取 rag_out/ 下的两个 jsonl）：
  python build_rag_index_sqlite_faiss.py --out_dir rag_out

快速冒烟（只建前 5000 条 view，验证流程）：
  python build_rag_index_sqlite_faiss.py --out_dir rag_out --max_views 5000

输出：
  rag_out/rag.db
  rag_out/qv_faiss.index
  rag_out/qv_index_meta.json
"""
import argparse
import json
import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Optional

import numpy as np
from tqdm import tqdm


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _json_dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False)


def _maybe_norm(v: np.ndarray) -> np.ndarray:
    # cosine: normalize to unit length
    v = v.astype("float32", copy=False)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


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


def rebuild(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS recipes;")
    cur.execute("DROP TABLE IF EXISTS query_views;")
    cur.execute("DROP TABLE IF EXISTS query_views_fts;")
    conn.commit()
    create_schema(conn)


def insert_recipes(conn: sqlite3.Connection, recipes_store: Path, batch_size: int = 2000) -> int:
    cur = conn.cursor()
    buf: List[Tuple] = []
    n = 0
    for rec in tqdm(iter_jsonl(recipes_store), desc="🧱 SQLite 写入 recipes_store"):
        buf.append((
            int(rec["recipe_id"]),
            rec.get("dish"),
            rec.get("name"),
            rec.get("author"),
            _json_dumps(rec.get("keywords", [])),
            rec.get("description", ""),
            _json_dumps(rec.get("recipeIngredient", [])),
            _json_dumps(rec.get("recipeInstructions", [])),
            _json_dumps(rec.get("tags", [])),
            rec.get("method", ""),
            float(rec.get("score", 0.0)),
            rec.get("rag_text", ""),
        ))
        n += 1
        if len(buf) >= batch_size:
            cur.executemany("""
            INSERT OR REPLACE INTO recipes(
                recipe_id, dish, name, author,
                keywords_json, description,
                ingredients_json, instructions_json, tags_json,
                method, score, rag_text
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?);
            """, buf)
            conn.commit()
            buf.clear()

    if buf:
        cur.executemany("""
        INSERT OR REPLACE INTO recipes(
            recipe_id, dish, name, author,
            keywords_json, description,
            ingredients_json, instructions_json, tags_json,
            method, score, rag_text
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?);
        """, buf)
        conn.commit()
    return n


def insert_query_views(conn: sqlite3.Connection, query_views: Path, batch_size: int = 5000, max_views: Optional[int] = None) -> int:
    cur = conn.cursor()
    buf_rows: List[Tuple] = []
    buf_fts: List[Tuple] = []
    n = 0
    it = iter_jsonl(query_views)
    pbar = tqdm(desc="🧱 SQLite 写入 query_views", total=max_views if max_views else None)
    for qv in it:
        qv_id = int(qv["qv_id"])
        recipe_id = int(qv["recipe_id"])
        dish = qv.get("dish", "")
        view = qv.get("view", "")
        query = qv.get("query", "")

        buf_rows.append((qv_id, recipe_id, dish, view, query))
        buf_fts.append((query, dish, view, qv_id))
        n += 1
        pbar.update(1)

        if max_views and n >= max_views:
            break

        if len(buf_rows) >= batch_size:
            cur.executemany("INSERT OR REPLACE INTO query_views(qv_id, recipe_id, dish, view, query) VALUES(?,?,?,?,?);", buf_rows)
            # content_rowid='qv_id' => 插入时显式 rowid
            cur.executemany("INSERT INTO query_views_fts(query, dish, view, rowid) VALUES(?,?,?,?);", buf_fts)
            conn.commit()
            buf_rows.clear()
            buf_fts.clear()

    pbar.close()

    if buf_rows:
        cur.executemany("INSERT OR REPLACE INTO query_views(qv_id, recipe_id, dish, view, query) VALUES(?,?,?,?,?);", buf_rows)
        cur.executemany("INSERT INTO query_views_fts(query, dish, view, rowid) VALUES(?,?,?,?);", buf_fts)
        conn.commit()

    return n


def build_faiss_index(
    query_views: Path,
    faiss_out: Path,
    embed_model_name: str,
    batch_size: int = 128,
    device: Optional[str] = None,
    max_views: Optional[int] = None,
) -> Dict:
    try:
        import faiss  # noqa
    except Exception as e:
        raise SystemExit(
            "未找到 faiss。\n"
            "Windows 请安装：pip install faiss-cpu\n"
            "Linux(可选GPU)：pip install faiss-gpu\n"
            f"原始错误：{e}"
        )

    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise SystemExit(f"未找到 sentence-transformers，请先 pip install sentence-transformers。\n原始错误：{e}")

    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"🚀 加载 embedding 模型: {embed_model_name} (device={device})")
    model = SentenceTransformer(embed_model_name, device=device)

    dim = int(model.get_sentence_embedding_dimension())
    print(f"✅ embedding dim = {dim}")

    # cosine 相似度：用 inner product + 归一化
    base_index = faiss.IndexFlatIP(dim)
    index = faiss.IndexIDMap2(base_index)

    qv_ids: List[int] = []
    texts: List[str] = []
    added = 0

    pbar = tqdm(desc="🔎 编码 + 写入 FAISS", total=max_views if max_views else None)

    for qv in iter_jsonl(query_views):
        qv_ids.append(int(qv["qv_id"]))
        texts.append(qv.get("query", ""))

        if len(texts) >= batch_size:
            emb = model.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
            emb = _maybe_norm(np.asarray(emb))
            ids = np.asarray(qv_ids, dtype="int64")
            index.add_with_ids(emb, ids)
            added += len(texts)
            texts.clear()
            qv_ids.clear()

        pbar.update(1)
        if max_views and pbar.n >= max_views:
            break

    if texts:
        emb = model.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
        emb = _maybe_norm(np.asarray(emb))
        ids = np.asarray(qv_ids, dtype="int64")
        index.add_with_ids(emb, ids)
        added += len(texts)

    pbar.close()

    faiss.write_index(index, str(faiss_out))
    meta = {
        "embed_model": embed_model_name,
        "embed_dim": dim,
        "metric": "cosine(ip+norm)",
        "num_indexed": int(added),
        "faiss_index": str(faiss_out),
        "query_views": str(query_views),
    }
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="rag_out", help="build_rag_views_v2.py 的输出目录")
    ap.add_argument("--recipes_store", type=str, default=None, help="默认: <out_dir>/recipes_store.jsonl")
    ap.add_argument("--query_views", type=str, default=None, help="默认: <out_dir>/query_views.jsonl")
    ap.add_argument("--db_path", type=str, default=None, help="默认: <out_dir>/rag.db")
    ap.add_argument("--faiss_path", type=str, default=None, help="默认: <out_dir>/qv_faiss.index")

    ap.add_argument("--embed_model", type=str, default="BAAI/bge-m3")
    ap.add_argument("--device", type=str, default=None, help="cuda / cpu / auto(None)")
    ap.add_argument("--batch_size", type=int, default=256)

    ap.add_argument("--max_views", type=int, default=None, help="只处理前 N 条 query_views（用于快速验证）")
    ap.add_argument("--rebuild", action="store_true", help="删除并重建 SQLite 表")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    recipes_store = Path(args.recipes_store) if args.recipes_store else out_dir / "recipes_store.jsonl"
    query_views = Path(args.query_views) if args.query_views else out_dir / "query_views.jsonl"
    db_path = Path(args.db_path) if args.db_path else out_dir / "rag.db"
    faiss_path = Path(args.faiss_path) if args.faiss_path else out_dir / "qv_faiss.index"
    meta_path = out_dir / "qv_index_meta.json"

    if not recipes_store.exists():
        raise SystemExit(f"找不到 recipes_store: {recipes_store}")
    if not query_views.exists():
        raise SystemExit(f"找不到 query_views: {query_views}")

    # 1) SQLite
    print(f"🗄️  构建 SQLite: {db_path}")
    conn = sqlite3.connect(str(db_path))
    if args.rebuild:
        rebuild(conn)
    else:
        create_schema(conn)

    n_recipes = insert_recipes(conn, recipes_store)
    n_views = insert_query_views(conn, query_views, max_views=args.max_views)

    print(f"✅ SQLite 完成：recipes={n_recipes}, views={n_views}")

    # 2) FAISS
    print(f"🧠 构建 FAISS: {faiss_path}")
    meta = build_faiss_index(
        query_views=query_views,
        faiss_out=faiss_path,
        embed_model_name=args.embed_model,
        batch_size=args.batch_size,
        device=args.device,
        max_views=args.max_views,
    )
    meta["sqlite_db"] = str(db_path)
    meta["views_in_db"] = int(n_views)
    meta["recipes_in_db"] = int(n_recipes)

    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("🎉 全部完成！")
    print("  - SQLite:", db_path)
    print("  - FAISS :", faiss_path)
    print("  - META  :", meta_path)

    conn.close()


if __name__ == "__main__":
    main()
