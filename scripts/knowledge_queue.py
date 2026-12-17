"""Prepare traceable local triage batches from unknown ingredient terms, never auto-publish."""

import argparse
from contextlib import closing
from pathlib import Path
import json
from agentic_recipe.knowledge.catalog import Catalog
from agentic_recipe.RAG.corpus import file_hash
from agentic_recipe.ingredients import ingredient
from agentic_recipe.RAG.retrieval import CorpusStore


def export(root, knowledge, out, limit):
    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")
    with closing(CorpusStore(root)) as store, closing(Catalog(knowledge, store.index_version)) as catalog:
        rows = {
            term: dict(
                term=term,
                frequency=count,
                sources=[],
                proposed_entity=None,
                relation=None,
                decision=None,
                reason="",
            )
            for term, count in catalog.db.execute(
                "SELECT term,frequency FROM unresolved WHERE term<>'' ORDER BY frequency DESC,term LIMIT ?",
                (limit,),
            )
        }
        for rid, raw in store.conn.execute(
            "SELECT recipe_id,ingredients_json FROM recipes ORDER BY recipe_id"
        ):
            for pos, item in enumerate(json.loads(raw), 1):
                row = rows.get(ingredient(item))
                if row and len(row["sources"]) < 3:
                    row["sources"].append(dict(recipe_id=rid, position=pos, text=item))
        if any(not row["sources"] for row in rows.values()):
            raise ValueError("untraceable term")
        batch = dict(
            corpus=store.index_version,
            catalog_sha256=file_hash(knowledge / "knowledge.db"),
            rows=list(rows.values()),
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf8") as f:
            json.dump(batch, f, ensure_ascii=False, indent=2)
        return dict(terms=len(rows), ingredient_rows=sum(row["frequency"] for row in rows.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/xcf"))
    p.add_argument("--knowledge", type=Path, default=Path("outputs/knowledge"))
    p.add_argument("--output", type=Path, default=Path("outputs/phase38/terms.json"))
    p.add_argument("--limit", type=int, default=100)
    args = p.parse_args()
    print(export(args.root, args.knowledge, args.output, args.limit))
