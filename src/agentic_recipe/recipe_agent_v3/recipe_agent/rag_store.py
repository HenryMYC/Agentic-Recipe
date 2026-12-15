"""SQLite FTS5 retrieval with optional ID-mapped FAISS vectors."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence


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
    ingredients: list[str]
    steps: list[str]


class SearchSource(Protocol):
    """The dialogue engine consumes ranked candidates, independently of the index."""

    expand_queries: bool

    def search(self, query: str, *, views: set[str], k: int) -> list[dict]: ...


class RecipeSource(SearchSource, Protocol):
    index_version: str

    def references(self, ids: list[int]) -> dict[int, dict]: ...


def fuse_ranks(
    vector: list[tuple[int, float]], lexical: list[tuple[int, float]]
) -> list[tuple[int, float]]:
    """Weighted reciprocal ranks. Missing items contribute nothing to that channel."""
    scores: dict[int, float] = {}
    for hits, weight in ((vector, 0.65), (lexical, 0.35)):
        seen = set()
        for qid, _ in hits:
            if qid not in seen:
                seen.add(qid)
                scores[qid] = scores.get(qid, 0.0) + weight / len(seen)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


class RAGStore:
    def __init__(
        self,
        db_path: Path | str,
        faiss_path: Path | None = None,
        meta_path: Path | None = None,
        emb_model_name: str = "BAAI/bge-m3",
    ):
        self.calls: Counter[str] = Counter()
        self.expand_queries = faiss_path is not None
        self.index = self.embedder = None
        self._positional_ids: list[int] | None = None
        if str(db_path) != ":memory:" and not Path(db_path).is_file():
            raise FileNotFoundError(db_path)
        self.index_version = "demo-v1"
        if str(db_path) != ":memory:":
            signature = hashlib.sha256()
            for path in (db_path, faiss_path, meta_path if faiss_path else None):
                if path:
                    stat = Path(path).stat()
                    signature.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
            self.index_version = signature.hexdigest()[:16]
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        if faiss_path is not None:
            try:
                self._load_vectors(faiss_path, meta_path, emb_model_name)
            except Exception:
                self.close()
                raise

    def _load_vectors(self, path: Path, meta_path: Path | None, model_name: str) -> None:
        import faiss
        from sentence_transformers import SentenceTransformer

        self.index = faiss.read_index(str(path))
        count = self.conn.execute("SELECT count(*) FROM query_views").fetchone()[0]
        if self.index.ntotal != count:
            raise ValueError("FAISS 与 query_views 条数不同，请使用同一次构建的索引和数据库。")
        if meta_path is not None:
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            if meta.get("embed_dim", self.index.d) != self.index.d:
                raise ValueError("元数据与 FAISS 的向量维度不符。")

        # IDMap/IDMap2 return qv_id directly. Older flat indexes return positions.
        if not isinstance(self.index, (faiss.IndexIDMap, faiss.IndexIDMap2)):
            self._positional_ids = [
                row[0] for row in self.conn.execute("SELECT qv_id FROM query_views ORDER BY qv_id")
            ]
        self.embedder = SentenceTransformer(model_name)

    def close(self) -> None:
        self.conn.close()

    def fts_search(self, query: str, *, views: set[str], k: int = 30) -> list[tuple[int, float]]:
        # Quote tokens as literals, including words like OR and NOT. Don't pass FTS syntax through.
        if views == {"ingredient"}:
            query = re.sub(r"(?:^只有|做什么菜$|能做什么$)", " ", query)
        terms = list(dict.fromkeys(re.findall(r"\w+", query)))[:32]
        if not terms or not views or k <= 0:
            return []
        op = " OR " if views == {"ingredient"} else " AND "
        match = op.join(f'"{term}"' for term in terms)
        placeholders = ",".join("?" for _ in views)
        self.calls["fts"] += 1
        rows = self.conn.execute(
            f"""SELECT rowid, -bm25(query_views_fts) AS score FROM query_views_fts
                WHERE query_views_fts MATCH ? AND view IN ({placeholders})
                ORDER BY score DESC, rowid LIMIT ?""",
            (match, *sorted(views), k),
        )
        return [(row[0], row[1]) for row in rows]

    def vector_search(self, query: str, *, views: set[str], k: int = 60) -> list[tuple[int, float]]:
        if self.index is None:
            raise RuntimeError("此检索库只启用了 SQLite FTS5。")
        import faiss
        import numpy as np

        self.calls["vector"] += 1
        emb = self.embedder.encode([query], show_progress_bar=False)
        emb = np.asarray(emb, dtype="float32")
        emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        distances, ids = self.index.search(emb, k)
        hits = []
        for score, label in zip(distances[0].tolist(), ids[0].tolist()):
            if label < 0:
                continue
            qid = label if self._positional_ids is None else self._positional_ids[label]
            hits.append((qid, -score if self.index.metric_type == faiss.METRIC_L2 else score))
        rows = self.fetch_query_views([qid for qid, _ in hits])
        return [(qid, score) for qid, score in hits if qid in rows and rows[qid].view in views]

    def fetch_recipes(self, recipe_ids: list[int]) -> dict[int, RecipeRow]:
        if not recipe_ids:
            return {}
        placeholders = ",".join("?" for _ in recipe_ids)
        rows = self.conn.execute(
            f"""SELECT recipe_id, name, dish, ingredients_json, instructions_json
                FROM recipes WHERE recipe_id IN ({placeholders})""",
            recipe_ids,
        )
        return {
            r[0]: RecipeRow(r[0], r[1], r[2], json.loads(r[3] or "[]"), json.loads(r[4] or "[]"))
            for r in rows
        }

    def references(self, ids: list[int]) -> dict[int, dict]:
        return {
            rid: {"name": r.dish, "ingredients": r.ingredients, "steps": r.steps}
            for rid, r in self.fetch_recipes(ids).items()
        }

    def fetch_query_views(self, qv_ids: list[int]) -> dict[int, QueryViewRow]:
        if not qv_ids:
            return {}
        placeholders = ",".join("?" for _ in qv_ids)
        rows = self.conn.execute(
            f"""SELECT qv_id, view, dish, query, recipe_id
                FROM query_views WHERE qv_id IN ({placeholders})""",
            qv_ids,
        )
        return {r[0]: QueryViewRow(*r) for r in rows}

    def search(self, query: str, *, views: set[str], k: int) -> list[dict]:
        self.calls["search"] += 1
        limit = max(80, k)
        lexical = self.fts_search(query, views=views, k=limit)
        if self.index is None:
            ranked = lexical
        else:
            vec = self.vector_search(query, views=views, k=limit)
            ranked = fuse_ranks(vec, lexical)
        rows = self.fetch_query_views([qid for qid, _ in ranked])
        recipes = self.fetch_recipes(list({v.recipe_id for v in rows.values()}))
        candidates = []
        for qid, score in ranked:
            view = rows.get(qid)
            if not view or view.recipe_id not in recipes:
                continue
            rec = recipes[view.recipe_id]
            candidates.append(
                {
                    "qv_id": qid,
                    "view": view.view,
                    "dish": view.dish,
                    "query": view.query,
                    "recipe_id": rec.recipe_id,
                    "name": rec.name,
                    "ingredients": rec.ingredients,
                    "steps": rec.steps,
                    "score": score,
                }
            )
        return candidates


def retrieve_recipes(
    store: SearchSource,
    *,
    query: str,
    views: Sequence[str],
    k: int = 12,
    exclude_recipe_ids: set[int] | None = None,
    dedupe_dish: bool = True,
) -> list[dict]:
    """The retrieval benchmark ranks dishes. Dialogue needs variants until after filtering."""
    if k <= 0:
        return []
    result = []
    seen = set()
    for item in store.search(query, views=set(views), k=k):
        rid = item["recipe_id"]
        key = item["dish"] if dedupe_dish else rid
        if (exclude_recipe_ids and rid in exclude_recipe_ids) or key in seen:
            continue
        seen.add(key)
        result.append(item)
        if len(result) >= k:
            break
    return result


def compact_candidates_for_selector(cands: list[dict[str, Any]], max_n: int = 10) -> str:
    slim = [
        {"recipe_id": c["recipe_id"], "dish": c["dish"], "ingredients": c["ingredients"][:10]}
        for c in cands[:max_n]
    ]
    return json.dumps(slim, ensure_ascii=False)
