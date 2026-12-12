# -*- coding: utf-8 -*-
"""
rag_search.py

最小可运行的检索 Demo（向量召回 + SQLite FTS 关键词召回）：
- 先从 FAISS 拿 topk_vec
- 再从 SQLite FTS5 拿 topk_kw
- 合并去重，返回对应 recipe 的 rag_text（完整菜谱上下文）

用法：
  python rag_search.py --out_dir rag_out --query "土豆烧牛肉怎么做" --topk 5

可选：
  python rag_search.py --out_dir rag_out --query "牛肉 土豆 家常菜" --view ingredient
"""
import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np


def _maybe_norm(v: np.ndarray) -> np.ndarray:
    v = v.astype("float32", copy=False)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


def load_meta(out_dir: Path) -> Dict[str, Any]:
    meta_path = out_dir / "qv_index_meta.json"
    if not meta_path.exists():
        raise SystemExit(f"找不到 {meta_path}，请先运行 build_rag_index_sqlite_faiss.py")
    return json.loads(meta_path.read_text("utf-8"))


def faiss_search(out_dir: Path, query: str, embed_model: str, topk: int) -> List[Tuple[int, float]]:
    import torch
    try:
        import faiss  # noqa
    except Exception as e:
        raise SystemExit(f"未找到 faiss：{e}\nWindows 请 pip install faiss-cpu")

    from sentence_transformers import SentenceTransformer

    index_path = out_dir / "qv_faiss.index"
    if not index_path.exists():
        raise SystemExit(f"找不到 {index_path}，请先运行 build_rag_index_sqlite_faiss.py")

    index = faiss.read_index(str(index_path))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(embed_model, device=device)

    q = model.encode([query], convert_to_numpy=True, show_progress_bar=False)
    q = _maybe_norm(np.asarray(q))
    D, I = index.search(q, topk)
    ids = I[0].tolist()
    sims = D[0].tolist()
    out = [(int(i), float(s)) for i, s in zip(ids, sims) if i != -1]
    return out


def sqlite_keyword_search(conn: sqlite3.Connection, query: str, topk: int) -> List[Tuple[int, float]]:
    # FTS5 的 bm25 越小越好 => 取负号当“相似度”
    cur = conn.cursor()
    try:
        rows = cur.execute(
            "SELECT rowid, -bm25(query_views_fts) AS score "
            "FROM query_views_fts WHERE query_views_fts MATCH ? "
            "ORDER BY bm25(query_views_fts) LIMIT ?;",
            (query, topk),
        ).fetchall()
    except sqlite3.OperationalError:
        # MATCH 语法对特殊字符敏感，兜底用简单 LIKE
        rows = cur.execute(
            "SELECT qv_id, 0.0 as score FROM query_views WHERE query LIKE ? LIMIT ?;",
            (f"%{query}%", topk),
        ).fetchall()

    return [(int(r[0]), float(r[1])) for r in rows]


def fetch_candidates(
    conn: sqlite3.Connection,
    qv_ids: List[int],
    view_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if not qv_ids:
        return []

    cur = conn.cursor()

    placeholders = ",".join(["?"] * len(qv_ids))
    sql = f"SELECT qv_id, recipe_id, dish, view, query FROM query_views WHERE qv_id IN ({placeholders});"
    rows = cur.execute(sql, qv_ids).fetchall()

    # optional view filter
    items = []
    for qv_id, recipe_id, dish, view, q in rows:
        if view_filter and view != view_filter:
            continue
        items.append({
            "qv_id": int(qv_id),
            "recipe_id": int(recipe_id),
            "dish": dish,
            "view": view,
            "query_view": q,
        })
    return items


def fetch_recipes(conn: sqlite3.Connection, recipe_ids: List[int]) -> Dict[int, Dict[str, Any]]:
    if not recipe_ids:
        return {}
    cur = conn.cursor()
    placeholders = ",".join(["?"] * len(recipe_ids))
    sql = (
        "SELECT recipe_id, dish, name, ingredients_json, instructions_json, tags_json, keywords_json, rag_text "
        f"FROM recipes WHERE recipe_id IN ({placeholders});"
    )
    rows = cur.execute(sql, recipe_ids).fetchall()

    out: Dict[int, Dict[str, Any]] = {}
    for rid, dish, name, ing_j, inst_j, tags_j, kw_j, rag_text in rows:
        out[int(rid)] = {
            "recipe_id": int(rid),
            "dish": dish,
            "name": name,
            "ingredients": json.loads(ing_j) if ing_j else [],
            "steps": json.loads(inst_j) if inst_j else [],
            "tags": json.loads(tags_j) if tags_j else [],
            "keywords": json.loads(kw_j) if kw_j else [],
            "rag_text": rag_text,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="rag_out")
    ap.add_argument("--query", type=str, required=True)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--topk_vec", type=int, default=8)
    ap.add_argument("--topk_kw", type=int, default=8)
    ap.add_argument("--view", type=str, default=None, help="how_to / ingredient / health（可选过滤）")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    meta = load_meta(out_dir)
    embed_model = meta["embed_model"]

    db_path = out_dir / "rag.db"
    if not db_path.exists():
        raise SystemExit(f"找不到 {db_path}，请先运行 build_rag_index_sqlite_faiss.py")

    conn = sqlite3.connect(str(db_path))

    vec_hits = faiss_search(out_dir, args.query, embed_model, args.topk_vec)
    kw_hits = sqlite_keyword_search(conn, args.query, args.topk_kw)

    # 合并：vector 优先，其次 keyword；同 qv_id 取最高分
    score_map: Dict[int, float] = {}
    for qv_id, s in vec_hits:
        score_map[qv_id] = max(score_map.get(qv_id, -1e9), s)
    for qv_id, s in kw_hits:
        score_map[qv_id] = max(score_map.get(qv_id, -1e9), s)

    # 排序取前 topk*2（再过滤 view）
    cand_ids = [k for k, _ in sorted(score_map.items(), key=lambda x: x[1], reverse=True)]
    cand_ids = cand_ids[: max(args.topk * 2, args.topk)]

    cands = fetch_candidates(conn, cand_ids, view_filter=args.view)
    # 再按 score 排
    cands.sort(key=lambda x: score_map.get(x["qv_id"], -1e9), reverse=True)

    # 取 topk
    cands = cands[: args.topk]
    recipe_ids = list({c["recipe_id"] for c in cands})
    recipes = fetch_recipes(conn, recipe_ids)

    results = []
    for c in cands:
        r = recipes.get(c["recipe_id"], {})
        results.append({
            "score": score_map.get(c["qv_id"], 0.0),
            "view": c["view"],
            "dish": c["dish"],
            "query_view": c["query_view"],
            "recipe_id": c["recipe_id"],
            "name": r.get("name"),
            "rag_text": r.get("rag_text"),
        })

    print(json.dumps({
        "query": args.query,
        "view_filter": args.view,
        "hits": results,
    }, ensure_ascii=False, indent=2))

    conn.close()


if __name__ == "__main__":
    main()
