# -*- coding: utf-8 -*-
'''
Quantitative retrieval evaluation for Recipe RAG (SQLite FTS5 + FAISS).

This patched version is simplified to ONLY evaluate two product-relevant scenarios:
- how_to  -> views=["how_to"]
- menu    -> views=["ingredient"]

It also reports BOTH:
- dish-level (multi-positive) metrics: treat any recipe_id under the same dish as correct
- strict recipe-level (single-label) metrics: only the labeled recipe_id is correct

Metrics:
- Hit@K (K in {1,3,5,10})
- MRR@10
- Latency (avg/p50/p95) in ms

Ground truth source:
- SQLite table `query_views` (qv_id, recipe_id, view, dish, query)

Evaluation modes:
1) --mode qv:
   uses query_views.query directly (optimistic upper bound)
2) --mode template (recommended):
   generates paraphrases for dish-based views and conservative rewrites for ingredient view
   to reduce "exact query in index" leakage.

Retrieval methods:
- hybrid (default): same as `retrieve_recipes` (vector + FTS fusion)
- vec: FAISS only
- fts: SQLite FTS only
- all: run all three for easy comparison
'''
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

if __package__:
    from .recipe_agent.rag_store import RAGStore, retrieve_recipes
else:
    from recipe_agent.rag_store import RAGStore, retrieve_recipes


KEEP_VIEWS: Set[str] = {"how_to", "ingredient"}


@dataclass
class QVRow:
    qv_id: int
    recipe_id: int
    view: str
    dish: str
    query: str


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def load_query_views(db_path: Path) -> List[QVRow]:
    conn = _connect(db_path)
    try:
        rows = conn.execute("SELECT qv_id, recipe_id, view, dish, query FROM query_views").fetchall()
        out: List[QVRow] = []
        for r in rows:
            view = str(r["view"] or "")
            if view not in KEEP_VIEWS:
                continue
            out.append(
                QVRow(
                    qv_id=int(r["qv_id"]),
                    recipe_id=int(r["recipe_id"]),
                    view=view,
                    dish=str(r["dish"] or ""),
                    query=str(r["query"] or ""),
                )
            )
        return out
    finally:
        conn.close()


def dish_to_recipes(qvs: List[QVRow]) -> Dict[str, Set[int]]:
    mp: Dict[str, Set[int]] = defaultdict(set)
    for r in qvs:
        dish = (r.dish or "").strip()
        if not dish:
            continue
        mp[dish].add(int(r.recipe_id))
    return mp


def group_existing_queries(qvs: List[QVRow]) -> Dict[int, Set[str]]:
    mp: Dict[int, Set[str]] = defaultdict(set)
    for r in qvs:
        mp[int(r.recipe_id)].add((r.query or "").strip())
    return mp


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return float("nan")
    vals2 = sorted(vals)
    k = int(round((len(vals2) - 1) * p))
    return vals2[max(0, min(len(vals2) - 1, k))]


# --- Paraphrase templates (dish-based: how_to only) ---
HOWTO_TPL = [
    "教我做{dish}",
    "怎么做{dish}",
    "{dish}怎么做",
    "{dish}的做法",
    "{dish}家常做法",
    "{dish}详细做法",
    "想学{dish}怎么做",
]


def make_template_query(view: str, dish: str, existing: Set[str]) -> Optional[str]:
    dish = (dish or "").strip()
    if not dish:
        return None
    if view != "how_to":
        return None

    cands = [tpl.format(dish=dish) for tpl in HOWTO_TPL]
    random.shuffle(cands)
    for q in cands:
        if q not in existing:
            return q
    q = f"想学：{dish}（家常）怎么做"
    if q in existing:
        return None
    return q


def ingredient_paraphrase(q: str) -> Optional[str]:
    s = (q or "").strip()
    if not s:
        return None
    # light conservative rewrite; avoid excessive creativity for ingredient queries
    if "做什么菜" in s and "只有" not in s and "能做什么" not in s:
        parts = s.replace("做什么菜", "").strip().split()
        if len(parts) >= 2:
            return "和".join(parts[:3]) + "可以做什么菜"
    if s.startswith("只有") and "能做什么" in s:
        mid = s.replace("只有", "").replace("能做什么", "").strip()
        mid = mid.replace("和", "、")
        return mid + "还能做什么菜"
    return None


def build_agent_views(scenario: str) -> List[str]:
    """Simplified mapping: how_to -> [how_to], menu -> [ingredient]."""
    if scenario == "how_to":
        return ["how_to"]
    if scenario == "menu":
        return ["ingredient"]
    return [scenario]


def _retrieve_by_method(
    store: RAGStore,
    *,
    query: str,
    views: Sequence[str],
    k: int,
    method: str,
) -> List[Dict[str, Any]]:
    """method in {hybrid, vec, fts}."""
    if method == "hybrid":
        return retrieve_recipes(store, query=query, views=views, k=k, exclude_recipe_ids=set())

    view_set = set(views)
    if method == "vec":
        qv_sc = store.vector_search(query, views=view_set, k=80)
    elif method == "fts":
        qv_sc = store.fts_search(query, views=view_set, k=80)
    else:
        raise ValueError(f"Unknown method: {method}")

    if not qv_sc:
        return []

    top_qv_ids = [qid for qid, _ in qv_sc[: max(60, k * 6)]]
    qv_map = store.fetch_query_views(top_qv_ids)

    recipe_ids: List[int] = []
    for qid in top_qv_ids:
        qv = qv_map.get(qid)
        if not qv:
            continue
        recipe_ids.append(int(qv.recipe_id))

    recipe_ids_uniq: List[int] = []
    seen_r: Set[int] = set()
    for rid in recipe_ids:
        if rid in seen_r:
            continue
        seen_r.add(rid)
        recipe_ids_uniq.append(rid)

    recipes = store.fetch_recipes(recipe_ids_uniq)

    out: List[Dict[str, Any]] = []
    seen_dish: Set[str] = set()
    for qid, score in qv_sc:
        qv = qv_map.get(qid)
        if not qv:
            continue
        rec = recipes.get(int(qv.recipe_id))
        if not rec:
            continue
        if qv.dish in seen_dish:
            continue
        seen_dish.add(qv.dish)
        out.append(
            {
                "qv_id": int(qv.qv_id),
                "view": str(qv.view),
                "dish": str(qv.dish),
                "query": str(qv.query),
                "recipe_id": int(rec.recipe_id),
                "name": rec.name,
                "ingredients": rec.ingredients,
                "steps": rec.steps,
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
    store: RAGStore,
    rows: List[QVRow],
    *,
    scenario: str,
    k: int,
    max_n: int,
    method: str,
    dish_gold: Dict[str, Set[int]],
) -> Dict[str, Any]:
    views = build_agent_views(scenario)

    lat_ms: List[float] = []
    ranks_strict: List[Optional[int]] = []
    ranks_dish: List[Optional[int]] = []
    hit_at_strict = {1: 0, 3: 0, 5: 0, 10: 0}
    hit_at_dish = {1: 0, 3: 0, 5: 0, 10: 0}
    denom = 0

    for r in rows[:max_n]:
        denom += 1
        t0 = time.perf_counter()
        cands = _retrieve_by_method(store, query=r.query, views=views, k=k, method=method)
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
        "lat_ms_p50": percentile(lat_ms, 0.50),
        "lat_ms_p95": percentile(lat_ms, 0.95),
    }


def format_table(rows: List[Dict[str, Any]]) -> str:
    cols = [
        "method",
        "scenario",
        "views",
        "n",
        "hit@1",
        "hit@3",
        "hit@5",
        "hit@10",
        "mrr@10",
        "hit@1_strict",
        "hit@3_strict",
        "hit@5_strict",
        "hit@10_strict",
        "mrr@10_strict",
        "lat_ms_avg",
        "lat_ms_p50",
        "lat_ms_p95",
    ]
    out = []
    out.append("| " + " | ".join(cols) + " |")
    out.append("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, float):
                if c.startswith("hit@") or c.startswith("mrr@"):
                    vals.append(f"{v:.3f}")
                else:
                    vals.append(f"{v:.1f}")
            else:
                vals.append(str(v))
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db_path", default="src/agentic_recipe/RAG/rag_out/rag_keep.db")
    ap.add_argument("--faiss_path", default="src/agentic_recipe/RAG/rag_out/qv_faiss_keep.index")
    ap.add_argument("--meta_path", default="src/agentic_recipe/RAG/rag_out/qv_index_meta.json")
    ap.add_argument("--emb_model", default="BAAI/bge-m3")
    ap.add_argument("--mode", choices=["qv", "template"], default="template")
    ap.add_argument("--method", choices=["hybrid", "vec", "fts", "all"], default="all")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--sample_per_view", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out_json", default="retrieval_eval_results_fts_template.json")
    args = ap.parse_args()

    random.seed(args.seed)

    db_path = Path(args.db_path)
    faiss_path = Path(args.faiss_path)
    meta_path = Path(args.meta_path)

    qvs = load_query_views(db_path)
    if not qvs:
        raise RuntimeError("query_views 表为空/不存在，或 view 过滤后为空。请确认 rag.db 是否正确。")

    dish_gold = dish_to_recipes(qvs)
    existing_by_recipe = group_existing_queries(qvs)

    by_view: Dict[str, List[QVRow]] = defaultdict(list)
    for r in qvs:
        by_view[r.view].append(r)

    eval_sets: Dict[str, List[QVRow]] = {}

    if args.mode == "qv":
        for view in ["how_to", "ingredient"]:
            rows = by_view.get(view, [])
            random.shuffle(rows)
            eval_sets[view] = rows[: args.sample_per_view]
    else:
        rows = by_view.get("how_to", [])
        random.shuffle(rows)
        picked: List[QVRow] = []
        seen_recipe: Set[int] = set()
        for r in rows:
            if r.recipe_id in seen_recipe:
                continue
            ex = existing_by_recipe.get(r.recipe_id, set())
            q2 = make_template_query("how_to", r.dish, ex)
            if not q2:
                continue
            picked.append(QVRow(qv_id=r.qv_id, recipe_id=r.recipe_id, view="how_to", dish=r.dish, query=q2))
            seen_recipe.add(r.recipe_id)
            if len(picked) >= args.sample_per_view:
                break
        eval_sets["how_to"] = picked

        rows = by_view.get("ingredient", [])
        random.shuffle(rows)
        picked2: List[QVRow] = []
        for r in rows:
            q2 = ingredient_paraphrase(r.query)
            if not q2:
                continue
            picked2.append(QVRow(qv_id=r.qv_id, recipe_id=r.recipe_id, view="ingredient", dish=r.dish, query=q2))
            if len(picked2) >= args.sample_per_view:
                break
        eval_sets["ingredient"] = picked2

    store = RAGStore(db_path=db_path, faiss_path=None if args.method == "fts" else faiss_path,
                     meta_path=meta_path, emb_model_name=args.emb_model)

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
                )
            )

    store.close()
    print("\n=== Retrieval Evaluation (how_to + ingredient only) ===")
    print(f"mode={args.mode}  method={args.method}  k={args.k}  sample_per_view={args.sample_per_view}  seed={args.seed}")
    print(format_table(results))

    out = {"args": vars(args), "results": results}
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved to: {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
