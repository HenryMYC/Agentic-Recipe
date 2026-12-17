"""Audit a private draft without running the agent or recording any rankings."""

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from agentic_recipe.evals.cases import load_cases
from agentic_recipe.ingredients import normalized
from agentic_recipe.RAG.corpus import file_hash
from agentic_recipe.RAG.retrieval import CorpusStore
from agentic_recipe.recipe_agent_v3.recipe_agent.food_filter import (
    candidate_violates_taboos,
)

PRIVATE = Path("evals/datasets/holdout/phase36-candidates.json")
DEV = Path("evals/datasets/experiments/agent36.json")


def script(case):
    return tuple(
        "".join(x for x in unicodedata.normalize("NFKC", t["user"]).lower() if x.isalnum())
        for t in case["turns"]
    )


def targets(cases):
    for c in cases:
        for t in c["turns"]:
            out = t["expected"].get("output", {})
            yield from out.get("acceptable_recipe_ids", [])
            yield from out.get("recipe_ids", [])


def audit(path, store):
    private = load_cases(path)
    if (
        private.get("split") != "holdout"
        or private.get("mode") != "corpus"
        or private.get("dataset_version") != store.index_version
    ):
        raise ValueError("wrong split, mode or corpus")
    cases = private["cases"]
    public = load_cases(DEV)["cases"]
    other = [
        c
        for p in Path("evals/datasets").glob("*/*.jsonl")
        if p.parent.name in ("regression", "dev")
        for c in load_cases(p)["cases"]
    ]
    other.extend(
        c for p in Path("evals/datasets/regression/phase2").glob("*.jsonl") for c in load_cases(p)["cases"]
    )
    for key in (script, lambda c: c["id"], lambda c: c.get("group_id")):
        if set(map(key, cases)).intersection(map(key, public + other)):
            raise ValueError("public overlap")
    if len(set(map(script, cases))) != len(cases):
        raise ValueError("duplicate task")
    if set(targets(cases)) & set(targets(public)):
        raise ValueError("shared explicit recipe ID")
    old = json.loads(Path("evals/datasets/experiments/retrieval.json").read_text(encoding="utf8"))
    blocked = {normalized(t) for c in old for t in c.get("titles", [])}
    forbidden_pairs = {tuple(sorted(map(normalized, c["foods"]))) for c in old if "foods" in c}
    forbidden_pairs.update(
        tuple(sorted(map(normalized, t["expected"]["output"]["covers"])))
        for c in public
        for t in c["turns"]
        if "covers" in t["expected"]["output"]
    )
    menus = [
        (c["id"], t["expected"]["output"])
        for c in cases
        for t in c["turns"]
        if "covers" in t["expected"]["output"]
    ]
    keys = [tuple(sorted(map(normalized, o["covers"]))) for _, o in menus]
    if len(set(keys)) != len(keys) or set(keys) & forbidden_pairs:
        raise ValueError("repeated inventory pair")
    # Construct feasibility witnesses by scanning the source, never using search scores.
    keywords = {x for pair in keys for x in pair}
    pool = defaultdict(list)
    names = {}
    for rid, dish, name, ing, steps in store.conn.execute(
        "SELECT recipe_id,dish,name,ingredients_json,instructions_json FROM recipes ORDER BY recipe_id"
    ):
        names[rid] = normalized(dish)
        items = json.loads(ing)
        combined = "\n".join(map(normalized, items))
        matches = [x for x in keywords if x in combined]
        if matches:
            ref = dict(dish=dish, name=name, ingredients=items, steps=json.loads(steps))
            for x in matches:
                pool[x].append(ref)
    for (cid, out), pair in zip(menus, keys, strict=True):
        if len(pair) != 2 or out["dish_count"] != 2:
            raise ValueError(cid)
        choices = []
        # Two distinct witnesses per item suffice to prove a two-dish menu exists.
        for item in pair:
            found = set()
            for ref in pool[item]:
                if ref["dish"] in found:
                    continue
                if not candidate_violates_taboos(ref, out.get("must_exclude", []))[0]:
                    found.add(ref["dish"])
                if len(found) == 2:
                    break
            choices.append(found)
        if not all(choices) or len(set.union(*choices)) < 2:
            raise ValueError(f"no independent witnesses for {cid}")
    seen = set()
    for c in cases:
        ids = set(targets([c]))
        if not ids:
            if not any("covers" in t["expected"]["output"] for t in c["turns"]):
                raise ValueError(c["id"])
            continue
        dishes = {names[rid] for rid in ids}
        if (
            len(dishes) != 1
            or dishes & (blocked | seen)
            or not all(x in normalized(c["turns"][0]["user"]) for x in dishes)
        ):
            raise ValueError(f"ambiguous title or overlap in {c['id']}")
        if any(t["expected"]["output"].get("fresh") for t in c["turns"]) and len(ids) < 2:
            raise ValueError("swap requires another recipe")
        seen.update(dishes)
    counts = Counter(
        "multi" if len(c["turns"]) > 1 else "dish" if set(targets([c])) else "menu" for c in cases
    )
    if counts != {"dish": 100, "menu": 100, "multi": 50}:
        raise ValueError("unexpected draft size")
    return dict(
        status="pending_independent_review",
        reviewer=None,
        source="synthetic",
        counts=dict(counts),
        turns=sum(len(c["turns"]) for c in cases),
        groups=len({c["group_id"] for c in cases}),
        title_tasks=len(seen),
        inventory_tasks=len(menus),
        sha256=file_hash(path),
        dev_sha256=file_hash(DEV),
        index_version=store.index_version,
        source_sha256=store.manifest["source_sha256"],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", type=Path, default=PRIVATE)
    p.add_argument("--root", type=Path, default=Path("outputs/xcf"))
    args = p.parse_args()
    with closing(CorpusStore(args.root)) as store:
        print(json.dumps(audit(args.cases, store), indent=2))


if __name__ == "__main__":
    main()
