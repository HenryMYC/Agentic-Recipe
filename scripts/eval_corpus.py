"""Paired, retrieval-only experiment. Reports contain IDs and labels, never source text."""

from __future__ import annotations

import argparse
import json
import platform
import sqlite3
from contextlib import closing
from importlib.metadata import version
from math import ceil, fsum, isfinite
from pathlib import Path
from time import perf_counter

from agentic_recipe.ingredients import ingredient, normalized
from agentic_recipe.RAG.corpus import file_hash, terms
from agentic_recipe.RAG.retrieval import METHODS, CorpusStore
from agentic_recipe.RAG.vectors import RERANKER, model_fingerprint

CASES = Path("evals/datasets/experiments/retrieval.json")
GROUPS = ("exact", "alias", "paraphrase", "ingredients")
ARMS = ("whole", *(m for m in METHODS if m != "adaptive"))
ROUTING = ("chinese", "hybrid", "adaptive")
DEPTH = 80


def load_cases():
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    if len({c["id"] for c in cases}) != len(cases) or len({c["query"] for c in cases}) != len(cases):
        raise ValueError("duplicate query or ID")
    for c in cases:
        key = "foods" if c["category"] == "ingredients" else "titles"
        if (
            c["category"] not in GROUPS
            or not c["query"].strip()
            or not c[key]
            or not all(x.strip() for x in c[key])
        ):
            raise ValueError(c["id"])
    return cases


def build_whole(db, source):
    """Runtime-only control with identical tokenization, a single document per recipe."""
    db.execute("CREATE VIRTUAL TABLE whole USING fts5(tokens)")
    rows = source.execute("SELECT recipe_id,dish,name,ingredients_json,instructions_json FROM recipes")

    def docs():
        for rid, dish, name, foods, steps in rows:
            text = " ".join([dish, name, *map(ingredient, json.loads(foods)), *json.loads(steps)])
            yield rid, " ".join(terms(text))

    db.executemany("INSERT INTO whole(rowid,tokens) VALUES(?,?)", docs())
    db.commit()


def rank(store, db, method, query, view):
    if method == "whole":
        match = " OR ".join(f'"{t}"' for t in terms(query)[:32])
        if not match:
            return []
        rows = db.execute(
            "SELECT rowid FROM whole WHERE whole MATCH ? ORDER BY bm25(whole),rowid LIMIT ?", (match, DEPTH)
        )
        return [row[0] for row in rows]
    return [i for i, _ in store.rank(query, view, method, DEPTH)]


def relevant(case, row):
    if "foods" in case:
        items = [normalized(item) for item in row.ingredients]
        return all(any(normalized(food) in item for item in items) for food in case["foods"])
    return normalized(row.dish) in {normalized(t) for t in case["titles"]}


def summarize(rows):
    n = len(rows)
    ranks = [r["first"] or 11 for r in rows]
    times = sorted(r["ms"] for r in rows)
    return dict(
        n=n,
        **{f"hit@{k}": sum(i <= k for i in ranks) for k in (1, 5, 10)},
        mrr10=round(fsum(1 / i for i in ranks if i <= 10) / n, 4),
        empty=sum(not r["ids"] for r in rows),
        mean_ms=round(fsum(times) / n, 3),
        p95_ms=times[ceil(0.95 * n) - 1],
    )


def aggregate(cases, rows):
    results = {}
    for method in rows:
        results[method] = {
            group: summarize(
                [rows[method][c["id"]] for c in cases if group == "all" or c["category"] == group]
            )
            for group in ("all", *GROUPS)
        }
    return results


def evaluate(root, neural, device, routing=False):
    cases = load_cases()
    methods = ROUTING if routing else ARMS if neural else ARMS[:3]
    with (
        closing(CorpusStore(root, methods[-1], device=device)) as store,
        closing(sqlite3.connect(":memory:")) as db,
    ):
        if not routing:
            build_whole(db, store.conn)
        environment = dict(
            python=platform.python_version(), sqlite=sqlite3.sqlite_version, machine=platform.machine()
        )
        report = dict(
            cases_sha256=file_hash(CASES), corpus=store.manifest, depth=DEPTH, environment=environment
        )
        if neural or routing:
            environment.update(
                {
                    pkg: version(pkg)
                    for pkg in ("torch", "transformers", "faiss-cpu", "numpy", "sentencepiece")
                }
            )
            report.update(
                device=store.embedder.device,
                vectors=json.loads((root / "vectors.json").read_text()),
                **({"reranker": model_fingerprint(RERANKER)} if not routing else {}),
            )
        rows = {m: {} for m in methods}
        for m in methods:
            rank(store, db, m, "青菜", "how_to")
        for i, c in enumerate(cases):
            view = "ingredient" if c["category"] == "ingredients" else "how_to"
            # Rotate the order to share cache warmup across arms. No labels in rank().
            offset = i % len(methods)
            for m in methods[offset:] + methods[:offset]:
                before = store.calls["vector"]
                started = perf_counter()
                ids = rank(store, db, m, c["query"], view)[:10]
                ms = round(1000 * (perf_counter() - started), 3)
                refs = store.fetch_recipes(ids)
                first = next((j for j, rid in enumerate(ids, 1) if relevant(c, refs[rid])), None)
                rows[m][c["id"]] = dict(ids=ids, first=first, ms=ms)
                if routing:
                    rows[m][c["id"]]["vector"] = store.calls["vector"] - before
        report.update(summary=aggregate(cases, rows), rows=rows)
        return report


def verify(report, store=None):
    cases = load_cases()
    rows = report["rows"]
    if (
        report["cases_sha256"] != file_hash(CASES)
        or report["depth"] != DEPTH
        or set(rows) not in (set(ARMS), set(ARMS[:3]), set(ROUTING))
    ):
        raise ValueError("experiment settings or cases changed")
    if "adaptive" in rows:
        for m in ROUTING:
            for row in rows[m].values():
                if row["vector"] not in (0, 1) or (m != "adaptive" and row["vector"] != int(m == "hybrid")):
                    raise ValueError("invalid routing counters")
    if "hybrid" in rows:
        vectors = report["vectors"]
        if (
            vectors["corpus"] != report["corpus"]["version"]
            or vectors["count"] != report["corpus"]["recipes"]
        ):
            raise ValueError("vector metadata mismatch")
    if store and store.manifest != report["corpus"]:
        raise ValueError("corpus mismatch")
    for arm in rows.values():
        if set(arm) != {c["id"] for c in cases}:
            raise ValueError("case mismatch")
        for case in cases:
            row = arm[case["id"]]
            ids, first = row["ids"], row["first"]
            if (
                len(ids) > 10
                or len(ids) != len(set(ids))
                or any(type(i) is not int or not 0 < i <= report["corpus"]["counts"]["lines"] for i in ids)
            ):
                raise ValueError("invalid candidate IDs")
            if (
                not isfinite(row["ms"])
                or row["ms"] < 0
                or (first is not None and not 1 <= first <= len(ids))
            ):
                raise ValueError("invalid timing or first hit")
            if store:
                refs = store.fetch_recipes(ids)
                if set(refs) != set(ids):
                    raise ValueError("unknown recipe ID")
                if first != next((j for j, rid in enumerate(ids, 1) if relevant(case, refs[rid])), None):
                    raise ValueError("incorrect label")
    if aggregate(cases, rows) != report["summary"]:
        raise ValueError("aggregate mismatch")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/xcf"))
    variants = p.add_mutually_exclusive_group()
    variants.add_argument("--neural", action="store_true")
    variants.add_argument("--routing", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--report", type=Path, default=Path("outputs/retrieval.json"))
    p.add_argument("--verify-report", type=Path)
    p.add_argument("--rescore", action="store_true", help="recheck recorded rankings using local SQLite")
    args = p.parse_args()
    if args.verify_report:
        result = json.loads(args.verify_report.read_text())
        if args.rescore:
            with closing(CorpusStore(args.root)) as store:
                verify(result, store)
        else:
            verify(result)
    else:
        if args.report.resolve() == CASES.resolve() or args.root.resolve() in args.report.resolve().parents:
            p.error("report must not replace cases or an index file")
        result = evaluate(args.root, args.neural, args.device, args.routing)
        verify(result)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for m, metrics in result["summary"].items():
        print(m, metrics["all"])


if __name__ == "__main__":
    main()
