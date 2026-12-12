# -*- coding: utf-8 -*-
"""
Quantitative retrieval evaluation for recipe-level baseline (non-HyDE).

Uses query_views (rag.db) to build evaluation queries and gold labels,
but retrieves directly from the recipe-level index (recipes.db + FAISS),
where each recipe_id is one chunk.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    import faiss  # type: ignore
except Exception as exc:  # pragma: no cover - env dependent
    raise RuntimeError("faiss is required: pip install faiss-cpu (or faiss-gpu)") from exc

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception as exc:  # pragma: no cover - env dependent
    raise RuntimeError("sentence-transformers is required: pip install sentence-transformers") from exc

try:
    from . import eval_retrieval as qv_eval  # type: ignore
except Exception:
    try:
        import eval_retrieval as qv_eval
    except Exception as exc:  # pragma: no cover - import path dependent
        raise SystemExit(
            "Failed to import eval_retrieval.py. Run this script from its directory "
            "or ensure recipe_agent_v3 is on PYTHONPATH."
        ) from exc


def _maybe_norm(v: np.ndarray) -> np.ndarray:
    v = v.astype("float32", copy=False)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


@dataclass
class RecipeRow:
    recipe_id: int
    dish: str
    name: str


class RecipeIndexStore:
    def __init__(
        self,
        *,
        db_path: Path,
        faiss_path: Path,
        emb_model_name: str,
        device: Optional[str] = None,
    ) -> None:
        import torch

        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.index = faiss.read_index(str(faiss_path))
        self._require_idmap()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedder = SentenceTransformer(emb_model_name, device=device)
        metric = getattr(self.index, "metric_type", None)
        self.is_l2 = metric == faiss.METRIC_L2
        self.has_fts = self._has_table("recipes_fts")

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass

    def _require_idmap(self) -> None:
        idmap2 = getattr(faiss, "IndexIDMap2", None)
        ok_types = (faiss.IndexIDMap,)
        if idmap2 is not None:
            ok_types = ok_types + (idmap2,)
        if not isinstance(self.index, ok_types):
            raise RuntimeError(
                "FAISS index must be IndexIDMap/IndexIDMap2 so recipe_id is preserved. "
                "Rebuild with build_recipe_index_sqlite_faiss.py."
            )

    def _has_table(self, name: str) -> bool:
        cur = self.conn.cursor()
        row = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone()
        return row is not None

    def vector_search(self, query: str, *, k: int = 60) -> List[Tuple[int, float]]:
        emb = self.embedder.encode([query], show_progress_bar=False)
        emb = _maybe_norm(np.asarray(emb))
        dists, ids = self.index.search(emb, int(k))  # type: ignore
        out: List[Tuple[int, float]] = []
        for dist_or_sim, rid in zip(dists[0].tolist(), ids[0].tolist()):
            if rid < 0:
                continue
            score = float(-dist_or_sim if self.is_l2 else dist_or_sim)
            out.append((int(rid), score))
        return out

    def fts_search(self, query: str, *, k: int = 60) -> List[Tuple[int, float]]:
        if not self.has_fts:
            raise RuntimeError("recipes_fts is missing. Rebuild without --no_fts or use --method vec.")
        q = re.sub(r"[^\w\u4e00-\u9fff\s]+", " ", query or "").strip()
        if not q:
            return []
        cur = self.conn.cursor()
        rows = cur.execute(
            "SELECT rowid AS recipe_id, -bm25(recipes_fts) AS score "
            "FROM recipes_fts WHERE recipes_fts MATCH ? "
            "ORDER BY bm25(recipes_fts) ASC LIMIT ?",
            (q, int(k)),
        ).fetchall()
        return [(int(r["recipe_id"]), float(r["score"])) for r in rows]

    def hybrid_search(
        self,
        query: str,
        *,
        vec_k: int = 80,
        fts_k: int = 80,
        alpha_vec: float = 0.65,
        alpha_fts: float = 0.35,
    ) -> List[Tuple[int, float]]:
        vec = self.vector_search(query, k=vec_k)
        fts = self.fts_search(query, k=fts_k)

        comb: Dict[int, Dict[str, float]] = {}
        for rid, s in vec:
            comb.setdefault(rid, {})["vec"] = max(comb.get(rid, {}).get("vec", -1e9), s)
        for rid, s in fts:
            comb.setdefault(rid, {})["fts"] = max(comb.get(rid, {}).get("fts", -1e9), s)

        if not comb:
            return []

        def rank_score(items: List[Tuple[int, float]]) -> Dict[int, float]:
            items = sorted(items, key=lambda x: x[1], reverse=True)
            out: Dict[int, float] = {}
            for rank, (rid, _) in enumerate(items[:200]):
                out[rid] = 1.0 / (1.0 + rank)
            return out

        vec_rank = rank_score([(rid, v.get("vec", -1e9)) for rid, v in comb.items()])
        fts_rank = rank_score([(rid, v.get("fts", -1e9)) for rid, v in comb.items()])

        fused: List[Tuple[int, float]] = []
        for rid in comb.keys():
            fused.append((rid, alpha_vec * vec_rank.get(rid, 0.0) + alpha_fts * fts_rank.get(rid, 0.0)))
        fused.sort(key=lambda x: x[1], reverse=True)
        return fused

    def fetch_recipes(self, recipe_ids: List[int]) -> Dict[int, RecipeRow]:
        if not recipe_ids:
            return {}
        cur = self.conn.cursor()
        placeholders = ",".join(["?"] * len(recipe_ids))
        sql = f"SELECT recipe_id, dish, name FROM recipes WHERE recipe_id IN ({placeholders})"
        rows = cur.execute(sql, tuple(recipe_ids)).fetchall()
        out: Dict[int, RecipeRow] = {}
        for r in rows:
            out[int(r["recipe_id"])] = RecipeRow(
                recipe_id=int(r["recipe_id"]),
                dish=str(r["dish"] or ""),
                name=str(r["name"] or ""),
            )
        return out


def _retrieve_by_method(
    store: RecipeIndexStore,
    *,
    query: str,
    views: Sequence[str],
    k: int,
    method: str,
    dedupe_by_dish: bool,
) -> List[Dict[str, Any]]:
    del views  # recipe-level index is not view-specific

    if method == "hybrid":
        scored = store.hybrid_search(query)
    elif method == "vec":
        scored = store.vector_search(query, k=80)
    elif method == "fts":
        scored = store.fts_search(query, k=80)
    else:
        raise ValueError(f"Unknown method: {method}")

    if not scored:
        return []

    top_ids = [rid for rid, _ in scored[: max(60, k * 6)]]
    recipes = store.fetch_recipes(top_ids)

    out: List[Dict[str, Any]] = []
    seen_dish: Set[str] = set()
    for rid, score in scored:
        rec = recipes.get(int(rid))
        if not rec:
            continue
        if dedupe_by_dish and rec.dish:
            if rec.dish in seen_dish:
                continue
            seen_dish.add(rec.dish)
        out.append(
            {
                "recipe_id": int(rec.recipe_id),
                "dish": rec.dish,
                "name": rec.name,
                "score": float(score),
            }
        )
        if len(out) >= int(k):
            break
    return out


def _first_rank_in_set(got_ids: List[int], gold: Set[int]) -> Optional[int]:
    if not gold:
        return None
    for i, rid in enumerate(got_ids, start=1):
        if rid in gold:
            return i
    return None


def eval_queries(
    store: RecipeIndexStore,
    rows: List[qv_eval.QVRow],
    *,
    scenario: str,
    k: int,
    max_n: int,
    method: str,
    dish_gold: Dict[str, Set[int]],
    dedupe_by_dish: bool,
) -> Dict[str, Any]:
    views = qv_eval.build_agent_views(scenario)

    lat_ms: List[float] = []
    ranks_strict: List[Optional[int]] = []
    ranks_dish: List[Optional[int]] = []
    hit_at_strict = {1: 0, 3: 0, 5: 0, 10: 0}
    hit_at_dish = {1: 0, 3: 0, 5: 0, 10: 0}
    denom = 0

    for r in rows[:max_n]:
        denom += 1
        t0 = time.perf_counter()
        cands = _retrieve_by_method(
            store,
            query=r.query,
            views=views,
            k=k,
            method=method,
            dedupe_by_dish=dedupe_by_dish,
        )
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        got_ids = [int(c["recipe_id"]) for c in cands]

        try:
            rk_s = got_ids.index(int(r.recipe_id)) + 1
        except ValueError:
            rk_s = None
        ranks_strict.append(rk_s)

        gold = dish_gold.get((r.dish or "").strip(), set())
        rk_d = _first_rank_in_set(got_ids, gold) if gold else rk_s
        ranks_dish.append(rk_d)

        for kk in list(hit_at_strict.keys()):
            if rk_s is not None and rk_s <= kk:
                hit_at_strict[kk] += 1
            if rk_d is not None and rk_d <= kk:
                hit_at_dish[kk] += 1

    def mrr_at(ranks: List[Optional[int]], kk: int) -> float:
        s = 0.0
        for rk in ranks:
            if rk is not None and rk <= kk:
                s += 1.0 / rk
        return s / max(1, denom)

    return {
        "method": method,
        "scenario": scenario,
        "views": views,
        "n": denom,
        "hit@1": hit_at_dish[1] / max(1, denom),
        "hit@3": hit_at_dish[3] / max(1, denom),
        "hit@5": hit_at_dish[5] / max(1, denom),
        "hit@10": hit_at_dish[10] / max(1, denom),
        "mrr@10": mrr_at(ranks_dish, 10),
        "hit@1_strict": hit_at_strict[1] / max(1, denom),
        "hit@3_strict": hit_at_strict[3] / max(1, denom),
        "hit@5_strict": hit_at_strict[5] / max(1, denom),
        "hit@10_strict": hit_at_strict[10] / max(1, denom),
        "mrr@10_strict": mrr_at(ranks_strict, 10),
        "lat_ms_avg": statistics.mean(lat_ms) if lat_ms else float("nan"),
        "lat_ms_p50": qv_eval.percentile(lat_ms, 0.50),
        "lat_ms_p95": qv_eval.percentile(lat_ms, 0.95),
    }


def _maybe_load_meta_model(meta_path: Path) -> Optional[str]:
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    embed_model = meta.get("embed_model")
    if not embed_model:
        return None
    p = Path(str(embed_model))
    if not p.is_absolute():
        candidate = (meta_path.parent / p).resolve()
        if candidate.exists():
            return str(candidate)
        return str(embed_model)
    return str(p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qv_db_path", default=r"E:\Agentic recipe\src\agentic_recipe\RAG\rag_out\rag.db")
    ap.add_argument("--recipe_db_path", default=r"E:\Agentic recipe\src\agentic_recipe\RAG\rag_out\recipes.db")
    ap.add_argument("--faiss_path", default=r"E:\Agentic recipe\src\agentic_recipe\RAG\rag_out\recipes_faiss.index")
    ap.add_argument("--meta_path", default=r"E:\Agentic recipe\src\agentic_recipe\RAG\rag_out\recipes_index_meta.json")
    ap.add_argument("--emb_model", default="BAAI/bge-m3")
    ap.add_argument("--device", default=None, help="cuda / cpu / auto(None)")
    ap.add_argument("--mode", choices=["qv", "template"], default="template")
    ap.add_argument("--method", choices=["hybrid", "vec", "fts", "all"], default="all")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--sample_per_view", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out_json", default="retrieval_eval_results_baseline.json")
    ap.add_argument("--no_dedupe_dish", action="store_true", help="Do not collapse results by dish")
    args = ap.parse_args()

    random.seed(args.seed)

    qv_db_path = Path(args.qv_db_path)
    recipe_db_path = Path(args.recipe_db_path)
    faiss_path = Path(args.faiss_path)
    meta_path = Path(args.meta_path)

    if args.emb_model == "BAAI/bge-m3":
        meta_model = _maybe_load_meta_model(meta_path)
        if meta_model and meta_model != args.emb_model:
            print(f"Using embed_model from meta: {meta_model}")
            args.emb_model = meta_model

    qvs = qv_eval.load_query_views(qv_db_path)
    if not qvs:
        raise RuntimeError("query_views is empty or missing in qv_db_path.")

    dish_gold = qv_eval.dish_to_recipes(qvs)
    existing_by_recipe = qv_eval.group_existing_queries(qvs)

    by_view: Dict[str, List[qv_eval.QVRow]] = {}
    for r in qvs:
        by_view.setdefault(r.view, []).append(r)

    eval_sets: Dict[str, List[qv_eval.QVRow]] = {}

    if args.mode == "qv":
        for view in ["how_to", "ingredient"]:
            rows = by_view.get(view, [])
            random.shuffle(rows)
            eval_sets[view] = rows[: args.sample_per_view]
    else:
        rows = by_view.get("how_to", [])
        random.shuffle(rows)
        picked: List[qv_eval.QVRow] = []
        seen_recipe: Set[int] = set()
        for r in rows:
            if r.recipe_id in seen_recipe:
                continue
            ex = existing_by_recipe.get(r.recipe_id, set())
            q2 = qv_eval.make_template_query("how_to", r.dish, ex)
            if not q2:
                continue
            picked.append(qv_eval.QVRow(qv_id=r.qv_id, recipe_id=r.recipe_id, view="how_to", dish=r.dish, query=q2))
            seen_recipe.add(r.recipe_id)
            if len(picked) >= args.sample_per_view:
                break
        eval_sets["how_to"] = picked

        rows = by_view.get("ingredient", [])
        random.shuffle(rows)
        picked2: List[qv_eval.QVRow] = []
        for r in rows:
            q2 = qv_eval.ingredient_paraphrase(r.query)
            if not q2:
                continue
            picked2.append(qv_eval.QVRow(qv_id=r.qv_id, recipe_id=r.recipe_id, view="ingredient", dish=r.dish, query=q2))
            if len(picked2) >= args.sample_per_view:
                break
        eval_sets["ingredient"] = picked2

    store = RecipeIndexStore(
        db_path=recipe_db_path,
        faiss_path=faiss_path,
        emb_model_name=args.emb_model,
        device=args.device,
    )

    scenarios = [
        ("how_to", eval_sets.get("how_to", [])),
        ("menu", eval_sets.get("ingredient", [])),
    ]

    methods = ["hybrid", "vec", "fts"] if args.method == "all" else [args.method]

    results: List[Dict[str, Any]] = []
    for method in methods:
        for sc, rows in scenarios:
            if not rows:
                continue
            results.append(
                eval_queries(
                    store,
                    rows,
                    scenario=sc,
                    k=args.k,
                    max_n=len(rows),
                    method=method,
                    dish_gold=dish_gold,
                    dedupe_by_dish=not args.no_dedupe_dish,
                )
            )

    print("\n=== Recipe-Level Retrieval Evaluation (baseline) ===")
    print(
        f"mode={args.mode}  method={args.method}  k={args.k}  "
        f"sample_per_view={args.sample_per_view}  seed={args.seed}"
    )
    print(qv_eval.format_table(results))

    out = {"args": vars(args), "results": results}
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved to: {args.out_json}")

    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
