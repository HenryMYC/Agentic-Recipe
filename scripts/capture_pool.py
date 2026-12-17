"""Capture title retrieval IDs, never raw corpus text, for paired development replay."""

import argparse
import json
from pathlib import Path
from contextlib import closing
from agentic_recipe.RAG.corpus import file_hash
from agentic_recipe.RAG.retrieval import CorpusStore
from agentic_recipe.recipe_agent_v3.recipe_agent.context import extract_dish_query

CASES = Path("evals/datasets/experiments/agent36.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/xcf"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("outputs/pool37.json"))
    args = parser.parse_args()
    pool = {}
    with closing(CorpusStore(args.root, "adaptive", device=args.device)) as store:
        for c in json.loads(CASES.read_text(encoding="utf-8")):
            turn = c["turns"][0]
            if "suggests" not in turn["expected"]["output"]:
                continue
            query = extract_dish_query(turn["user"])
            pool[c["case_id"]] = {
                m: [i for i, _ in store.rank(query, "how_to", m, 80)]
                for m in ("chinese", "hybrid", "adaptive")
            }
            print(c["case_id"], flush=True)
        data = dict(
            index_version=store.index_version,
            cases_sha256=file_hash(CASES),
            vectors_sha256=file_hash(args.root / "recipes.faiss"),
            pool=pool,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data) + "\n")


if __name__ == "__main__":
    main()
