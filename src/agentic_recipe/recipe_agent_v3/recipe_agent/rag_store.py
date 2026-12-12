# -*- coding: utf-8 -*-
"""
RAG Store + retrieval tool.
SQLite FTS5 + FAISS hybrid retrieval with rank fusion.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    import faiss  # type: ignore
except Exception as e:
    raise RuntimeError("需要先安装 faiss-cpu 或 faiss-gpu") from e

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception as e:
    raise RuntimeError("需要先安装 sentence-transformers") from e

logger = logging.getLogger(__name__)


def _maybe_norm(v: np.ndarray) -> np.ndarray:
    v = v.astype("float32", copy=False)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


@dataclass
class QueryViewRow:
    qv_id: int
    view: str
    dish: str
    query: str
    recipe_id: int


@dataclass
class RecipeRow:
    recipe_id: int
    name: str
    dish: str
    ingredients: List[str]
    steps: List[str]


@dataclass
class RAGStore:
    db_path: Path
    faiss_path: Path
    meta_path: Path
    emb_model_name: str = "BAAI/bge-m3"

    # runtime
    conn: sqlite3.Connection = field(init=False)
    index: Any = field(init=False)
    meta: List[QueryViewRow] = field(init=False)
    embedder: Any = field(init=False)

    def __post_init__(self):
        # Allow access from FastAPI threadpool workers.
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.index = faiss.read_index(str(self.faiss_path))
        self.meta = self._load_meta(self.meta_path)
        self.embedder = SentenceTransformer(self.emb_model_name)

        metric = getattr(self.index, "metric_type", None)
        logger.info("FAISS index loaded. metric_type=%s", metric)

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass

    def _load_meta(self, path: Path) -> List[QueryViewRow]:
        """
        meta json is metadata; actual rows are stored in SQLite query_views table.
        """
        if path.exists():
            try:
                json.load(path.open("r", encoding="utf-8"))
            except Exception:
                pass

        rows: List[QueryViewRow] = []
        cur = self.conn.cursor()
        for r in cur.execute("SELECT qv_id, view, dish, query, recipe_id FROM query_views ORDER BY qv_id").fetchall():
            rows.append(
                QueryViewRow(
                    qv_id=int(r["qv_id"]),
                    view=str(r["view"]),
                    dish=str(r["dish"]),
                    query=str(r["query"]),
                    recipe_id=int(r["recipe_id"]),
                )
            )
        return rows

    def fts_search(self, query: str, *, views: Set[str], k: int = 30) -> List[Tuple[int, float]]:
        """
        Return list of (qv_id, score) where higher is better.
        """
        q = re.sub(r"[^\w\u4e00-\u9fff\s]+", " ", query or "").strip()
        if not q:
            return []
        cur = self.conn.cursor()
        sql = """
        SELECT rowid AS qv_id, view, -bm25(query_views_fts) AS score
        FROM query_views_fts
        WHERE query_views_fts MATCH ?
        ORDER BY bm25(query_views_fts) ASC
        LIMIT ?
        """
        out: List[Tuple[int, float]] = []
        for row in cur.execute(sql, (q, int(k))).fetchall():
            if row["view"] not in views:
                continue
            out.append((int(row["qv_id"]), float(row["score"])))
        return out

    def vector_search(self, query: str, *, views: Set[str], k: int = 60) -> List[Tuple[int, float]]:
        """
        Return list of (qv_id, score) where higher is better.

        For L2-based FAISS indexes, convert distance to negative score.
        """
        emb = self.embedder.encode([query], show_progress_bar=False)
        emb = _maybe_norm(np.asarray(emb))
        D, I = self.index.search(emb, int(k))  # type: ignore

        metric = getattr(self.index, "metric_type", None)
        is_l2 = metric == faiss.METRIC_L2

        out: List[Tuple[int, float]] = []
        for dist_or_sim, idx in zip(D[0].tolist(), I[0].tolist()):
            if idx < 0 or idx >= len(self.meta):
                continue
            qv = self.meta[idx]
            if qv.view not in views:
                continue
            score = float(-dist_or_sim if is_l2 else dist_or_sim)
            out.append((qv.qv_id, score))
        return out

    def fetch_recipes(self, recipe_ids: List[int]) -> Dict[int, RecipeRow]:
        if not recipe_ids:
            return {}
        cur = self.conn.cursor()
        placeholders = ",".join(["?"] * len(recipe_ids))
        sql = f"SELECT recipe_id, name, dish, ingredients_json, instructions_json FROM recipes WHERE recipe_id IN ({placeholders})"
        rows = cur.execute(sql, tuple(recipe_ids)).fetchall()
        out: Dict[int, RecipeRow] = {}
        for r in rows:
            out[int(r["recipe_id"])] = RecipeRow(
                recipe_id=int(r["recipe_id"]),
                name=str(r["name"]),
                dish=str(r["dish"]),
                ingredients=json.loads(r["ingredients_json"] or "[]"),
                steps=json.loads(r["instructions_json"] or "[]"),
            )
        return out

    def fetch_query_views(self, qv_ids: List[int]) -> Dict[int, QueryViewRow]:
        if not qv_ids:
            return {}
        cur = self.conn.cursor()
        placeholders = ",".join(["?"] * len(qv_ids))
        sql = f"SELECT qv_id, view, dish, query, recipe_id FROM query_views WHERE qv_id IN ({placeholders})"
        rows = cur.execute(sql, tuple(qv_ids)).fetchall()
        out: Dict[int, QueryViewRow] = {}
        for r in rows:
            out[int(r["qv_id"])] = QueryViewRow(
                qv_id=int(r["qv_id"]),
                view=str(r["view"]),
                dish=str(r["dish"]),
                query=str(r["query"]),
                recipe_id=int(r["recipe_id"]),
            )
        return out


def retrieve_recipes(
    store: RAGStore,
    *,
    query: str,
    views: Sequence[str],
    k: int = 12,
    exclude_recipe_ids: Optional[Set[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Hybrid retrieval tool: vector + FTS, rank fusion.
    Returns List[dict] containing recipe_id/dish/view/query/ingredients/steps/score.
    """
    exclude_recipe_ids = exclude_recipe_ids or set()
    view_set = set(views)

    vec = store.vector_search(query, views=view_set, k=80)
    fts = store.fts_search(query, views=view_set, k=80)

    comb: Dict[int, Dict[str, float]] = {}
    for qv_id, s in vec:
        comb.setdefault(qv_id, {})["vec"] = max(comb.get(qv_id, {}).get("vec", -1e9), s)
    for qv_id, s in fts:
        comb.setdefault(qv_id, {})["fts"] = max(comb.get(qv_id, {}).get("fts", -1e9), s)

    if not comb:
        return []

    def rank_score(items: List[Tuple[int, float]]) -> Dict[int, float]:
        items = sorted(items, key=lambda x: x[1], reverse=True)
        out: Dict[int, float] = {}
        for rank, (qid, _) in enumerate(items[:200]):
            out[qid] = 1.0 / (1.0 + rank)
        return out

    vec_rank = rank_score([(qid, v.get("vec", -1e9)) for qid, v in comb.items()])
    fts_rank = rank_score([(qid, v.get("fts", -1e9)) for qid, v in comb.items()])

    fused: List[Tuple[int, float]] = []
    for qv_id in comb.keys():
        fused.append((qv_id, 0.65 * vec_rank.get(qv_id, 0.0) + 0.35 * fts_rank.get(qv_id, 0.0)))
    fused.sort(key=lambda x: x[1], reverse=True)

    top_qv_ids = [qid for qid, _ in fused[: max(60, k * 6)]]
    qv_map = store.fetch_query_views(top_qv_ids)

    recipe_ids: List[int] = []
    for qid in top_qv_ids:
        qv = qv_map.get(qid)
        if not qv:
            continue
        recipe_ids.append(int(qv.recipe_id))

    # unique recipe ids (preserve order)
    recipe_ids_uniq: List[int] = []
    seen: Set[int] = set()
    for rid in recipe_ids:
        if rid in seen:
            continue
        seen.add(rid)
        recipe_ids_uniq.append(rid)

    recipes = store.fetch_recipes(recipe_ids_uniq)

    out: List[Dict[str, Any]] = []
    seen_dish: Set[str] = set()

    for qv_id, score in fused:
        qv = qv_map.get(qv_id)
        if not qv:
            continue
        if qv.recipe_id in exclude_recipe_ids:
            continue
        rec = recipes.get(qv.recipe_id)
        if not rec:
            continue
        if qv.dish in seen_dish:
            continue
        seen_dish.add(qv.dish)

        out.append(
            {
                "qv_id": qv.qv_id,
                "view": qv.view,
                "dish": qv.dish,
                "query": qv.query,
                "recipe_id": rec.recipe_id,
                "name": rec.name,
                "ingredients": rec.ingredients,
                "steps": rec.steps,
                "score": float(score),
            }
        )
        if len(out) >= int(k):
            break

    return out


def compact_candidates_for_selector(cands: List[Dict[str, Any]], max_n: int = 10) -> str:
    """
    Compact candidates for LLM selector:
    only keep fields useful for selection (avoid prompt bloat).
    """
    slim = []
    for c in cands[:max_n]:
        slim.append(
            {
                "recipe_id": int(c["recipe_id"]),
                "dish": c["dish"],
                "ingredients": (c.get("ingredients") or [])[:10],
            }
        )
    return json.dumps(slim, ensure_ascii=False)
