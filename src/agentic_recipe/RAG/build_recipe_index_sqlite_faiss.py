# -*- coding: utf-8 -*-
"""
build_recipe_index_sqlite_faiss.py

Build a recipe-level index (one vector per recipe_id) from recipes_store.jsonl.
Outputs:
  - SQLite DB with recipes table (+ recipes_fts if enabled)
  - FAISS index with recipe_id as the ID
  - meta json for bookkeeping

Example:
  python build_recipe_index_sqlite_faiss.py --out_dir rag_out
  python build_recipe_index_sqlite_faiss.py --out_dir rag_out --max_recipes 5000
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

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
    v = v.astype("float32", copy=False)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


def _list_to_text(x) -> str:
    if not x:
        return ""
    if isinstance(x, list):
        return " ".join(str(v) for v in x if v is not None)
    return str(x)


def build_fallback_text(rec: Dict) -> str:
    parts: List[str] = []
    for key in ["name", "dish", "description"]:
        val = rec.get(key)
        if val:
            parts.append(str(val))

    for key in ["keywords", "tags"]:
        val = _list_to_text(rec.get(key) or [])
        if val:
            parts.append(val)

    ings = rec.get("recipeIngredient") or rec.get("ingredients") or []
    ing_txt = _list_to_text(ings)
    if ing_txt:
        parts.append("Ingredients: " + ing_txt)

    steps = rec.get("recipeInstructions") or rec.get("steps") or []
    step_txt = _list_to_text(steps)
    if step_txt:
        parts.append("Steps: " + step_txt)

    return "\n".join(parts).strip()


def pick_text(rec: Dict, text_key: str) -> str:
    if text_key:
        val = rec.get(text_key)
        if isinstance(val, list):
            val = _list_to_text(val)
        if val:
            return str(val)
    if rec.get("rag_text"):
        return str(rec.get("rag_text"))
    return build_fallback_text(rec)


def create_schema(conn: sqlite3.Connection, *, with_fts: bool) -> None:
    cur = conn.cursor()
    cur.execute("PRAGMA synchronous=NORMAL;")
    cur.execute("PRAGMA temp_store=MEMORY;")

    cur.execute(
        """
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
    """
    )

    if with_fts:
        try:
            cur.execute(
                """
            CREATE VIRTUAL TABLE IF NOT EXISTS recipes_fts
            USING fts5(content, dish, name);
            """
            )
        except sqlite3.OperationalError as exc:
            raise SystemExit(
                "FTS5 is not available in this SQLite build. "
                "Re-run with --no_fts to skip recipes_fts."
            ) from exc

    cur.execute("CREATE INDEX IF NOT EXISTS idx_recipe_dish ON recipes(dish);")
    conn.commit()


def rebuild(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS recipes;")
    cur.execute("DROP TABLE IF EXISTS recipes_fts;")
    conn.commit()


def insert_recipes(
    conn: sqlite3.Connection,
    recipes_store: Path,
    *,
    batch_size: int = 2000,
    max_recipes: Optional[int] = None,
    with_fts: bool = True,
    text_key: str = "rag_text",
) -> int:
    cur = conn.cursor()
    buf_rows: List[Tuple] = []
    buf_fts: List[Tuple] = []
    n = 0
    pbar = tqdm(desc="SQLite insert recipes", total=max_recipes if max_recipes else None)
    for rec in iter_jsonl(recipes_store):
        rid = rec.get("recipe_id", rec.get("id"))
        if rid is None:
            continue
        try:
            rid = int(rid)
        except Exception:
            continue

        dish = rec.get("dish")
        name = rec.get("name")
        author = rec.get("author")
        keywords = rec.get("keywords", [])
        description = rec.get("description", "")
        ingredients = rec.get("recipeIngredient") or rec.get("ingredients") or []
        instructions = rec.get("recipeInstructions") or rec.get("steps") or []
        tags = rec.get("tags", [])
        method = rec.get("method", "")
        score = float(rec.get("score", 0.0))
        rag_text = rec.get("rag_text") or build_fallback_text(rec)

        buf_rows.append(
            (
                rid,
                dish,
                name,
                author,
                _json_dumps(keywords),
                description,
                _json_dumps(ingredients),
                _json_dumps(instructions),
                _json_dumps(tags),
                method,
                score,
                rag_text,
            )
        )

        if with_fts:
            fts_text = pick_text(rec, text_key)
            buf_fts.append((rid, fts_text, dish or "", name or ""))

        n += 1
        pbar.update(1)
        if max_recipes and n >= max_recipes:
            break

        if len(buf_rows) >= batch_size:
            cur.executemany(
                """
                INSERT OR REPLACE INTO recipes(
                    recipe_id, dish, name, author,
                    keywords_json, description,
                    ingredients_json, instructions_json, tags_json,
                    method, score, rag_text
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?);
                """,
                buf_rows,
            )
            if with_fts and buf_fts:
                cur.executemany(
                    "INSERT INTO recipes_fts(rowid, content, dish, name) VALUES(?,?,?,?);",
                    buf_fts,
                )
            conn.commit()
            buf_rows.clear()
            buf_fts.clear()

    pbar.close()

    if buf_rows:
        cur.executemany(
            """
            INSERT OR REPLACE INTO recipes(
                recipe_id, dish, name, author,
                keywords_json, description,
                ingredients_json, instructions_json, tags_json,
                method, score, rag_text
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?);
            """,
            buf_rows,
        )
        if with_fts and buf_fts:
            cur.executemany(
                "INSERT INTO recipes_fts(rowid, content, dish, name) VALUES(?,?,?,?);",
                buf_fts,
            )
        conn.commit()

    return n


def build_faiss_index(
    recipes_store: Path,
    faiss_out: Path,
    embed_model_name: str,
    *,
    batch_size: int = 128,
    device: Optional[str] = None,
    max_recipes: Optional[int] = None,
    text_key: str = "rag_text",
) -> Dict:
    try:
        import faiss  # noqa
    except Exception as e:
        raise SystemExit(
            "faiss is required. Install with: pip install faiss-cpu\n"
            f"Original error: {e}"
        )

    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise SystemExit(
            "sentence-transformers is required. Install with: pip install sentence-transformers\n"
            f"Original error: {e}"
        )

    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading embedding model: {embed_model_name} (device={device})")
    model = SentenceTransformer(embed_model_name, device=device)

    dim = int(model.get_sentence_embedding_dimension())
    print(f"Embedding dim = {dim}")

    base_index = faiss.IndexFlatIP(dim)
    index = faiss.IndexIDMap2(base_index)

    recipe_ids: List[int] = []
    texts: List[str] = []
    added = 0

    pbar = tqdm(desc="Encode + add FAISS", total=max_recipes if max_recipes else None)
    for rec in iter_jsonl(recipes_store):
        rid = rec.get("recipe_id", rec.get("id"))
        if rid is None:
            continue
        try:
            rid = int(rid)
        except Exception:
            continue
        recipe_ids.append(rid)
        texts.append(pick_text(rec, text_key))

        if len(texts) >= batch_size:
            emb = model.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
            emb = _maybe_norm(np.asarray(emb))
            ids = np.asarray(recipe_ids, dtype="int64")
            index.add_with_ids(emb, ids)
            added += len(texts)
            texts.clear()
            recipe_ids.clear()

        pbar.update(1)
        if max_recipes and pbar.n >= max_recipes:
            break

    if texts:
        emb = model.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
        emb = _maybe_norm(np.asarray(emb))
        ids = np.asarray(recipe_ids, dtype="int64")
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
        "recipes_store": str(recipes_store),
        "text_key": text_key,
    }
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="rag_out", help="Output dir for DB/index files")
    ap.add_argument("--recipes_store", type=str, default=None, help="Default: <out_dir>/recipes_store.jsonl")
    ap.add_argument("--db_path", type=str, default=None, help="Default: <out_dir>/recipes.db")
    ap.add_argument("--faiss_path", type=str, default=None, help="Default: <out_dir>/recipes_faiss.index")
    ap.add_argument("--meta_path", type=str, default=None, help="Default: <out_dir>/recipes_index_meta.json")

    ap.add_argument("--embed_model", type=str, default="BAAI/bge-m3")
    ap.add_argument("--device", type=str, default="cuda", help="cuda / cpu / auto(None)")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--text_key", type=str, default="rag_text", help="Field used for embedding/FTS")

    ap.add_argument("--max_recipes", type=int, default=None, help="Only process first N recipes")
    ap.add_argument("--rebuild", action="store_true", help="Drop and recreate tables")
    ap.add_argument("--no_fts", action="store_true", help="Skip recipes_fts creation")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    recipes_store = Path(args.recipes_store) if args.recipes_store else out_dir / "recipes_store.jsonl"
    db_path = Path(args.db_path) if args.db_path else out_dir / "recipes.db"
    faiss_path = Path(args.faiss_path) if args.faiss_path else out_dir / "recipes_faiss.index"
    meta_path = Path(args.meta_path) if args.meta_path else out_dir / "recipes_index_meta.json"

    if not recipes_store.exists():
        raise SystemExit(f"recipes_store not found: {recipes_store}")

    with_fts = not args.no_fts

    print(f"Build SQLite: {db_path}")
    conn = sqlite3.connect(str(db_path))
    if args.rebuild:
        rebuild(conn)
    create_schema(conn, with_fts=with_fts)

    n_recipes = insert_recipes(
        conn,
        recipes_store,
        batch_size=args.batch_size,
        max_recipes=args.max_recipes,
        with_fts=with_fts,
        text_key=args.text_key,
    )
    print(f"SQLite done: recipes={n_recipes}")

    print(f"Build FAISS: {faiss_path}")
    meta = build_faiss_index(
        recipes_store=recipes_store,
        faiss_out=faiss_path,
        embed_model_name=args.embed_model,
        batch_size=args.batch_size,
        device=args.device,
        max_recipes=args.max_recipes,
        text_key=args.text_key,
    )

    meta["sqlite_db"] = str(db_path)
    meta["recipes_in_db"] = int(n_recipes)
    meta["fts_enabled"] = bool(with_fts)

    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Done.")
    print("  - SQLite:", db_path)
    print("  - FAISS :", faiss_path)
    print("  - META  :", meta_path)

    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
