"""Audit the published Phase 4 failures without changing the task labels."""

import argparse
from contextlib import closing
import json
from pathlib import Path

from agentic_recipe.RAG.corpus import file_hash
from agentic_recipe.RAG.retrieval import CorpusStore
from agentic_recipe.ingredients import normalized


CASES = Path("evals/datasets/experiments/agent36.json")
REPORT = Path("docs/reports/phase4-agent.json")
POOL = Path("docs/reports/phase3.7-pool.json")
NOTES = Path("docs/clarification-cases.md")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(report, store=None):
    cases = {c["case_id"]: c for c in read(CASES) if c["group_id"] == "X36-clarify"}
    pool = read(POOL)
    labels = read(CASES.with_name("relevance37.json"))
    if (
        len(cases) != 12
        or file_hash(CASES) != report["inputs"].get(CASES.as_posix(), report["inputs"].get(CASES.name))
        or not report["index"] == pool["index_version"] == labels["index_version"]
        or labels["pool_sha256"] != file_hash(POOL)
        or (store and store.index_version != report["index"])
    ):
        raise ValueError("different experiment inputs")
    notes = NOTES.read_text(encoding="utf-8").splitlines()
    failures = {}
    for mode in ("frozen", "live"):
        for arm in "RCDE":
            rows = report["runs"][mode][arm]
            failed = {r["id"]: r for r in rows if not r["passed"]}
            if len(rows) != 60 or len(failed) != 4 or not failed.keys() <= cases.keys():
                raise ValueError("unexpected failure set")
            for cid, row in failed.items():
                first, second = cases[cid]["turns"]
                ids = row["suggestions"]
                if (
                    row["issues"] != ["1.retrieval.suggests"]
                    or row["statuses"] != ["clarify", "ok"]
                    or len(ids) != 3
                    or len(row["ids"]) != 1
                    or not second["restore"]
                    or row["ids"][0] not in second["expected"]["output"]["acceptable_recipe_ids"]
                    or labels["grades"][cid][str(ids[0])] != 3
                ):
                    raise ValueError(f"{mode}/{arm}/{cid} no longer matches the case study")
                record = (ids, row["ids"][0])
                if failures.setdefault(cid, record) != record:
                    raise ValueError(f"variant drift for {cid}")
    if len(failures) != 4:
        raise ValueError("unpaired case sets")
    for cid, (ids, final) in failures.items():
        first = cases[cid]["turns"][0]
        (target,) = first["expected"]["output"]["suggests"]
        (line,) = [line for line in notes if line.startswith("| " + cid[-3:] + "　")]
        if first["user"] not in line or f"| {target} |" not in line or not line.endswith(f"| {final} |"):
            raise ValueError(f"incorrect description for {cid}")
        if store:
            raw = pool["pool"][cid]["adaptive"]
            refs = store.references(raw)
            rank = next(
                (
                    str(i)
                    for i, rid in enumerate(raw, 1)
                    if normalized(refs[rid]["name"]) == normalized(target)
                ),
                "前 80 未召回",
            )
            names = "、".join(f"{refs[rid]['name']}（{rid}）" for rid in ids)
            if f"| {names} | {rank} |" not in line:
                raise ValueError(f"incorrect title or raw rank for {cid}")
        else:
            positions = [line.index(f"（{i}）") for i in ids]
            if positions != sorted(positions):
                raise ValueError(f"incorrect ordering for {cid}")
    print(
        "Verified 4 paired clarification failures and second-turn recovery",
        "with corpus" if store else "from reports",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--corpus", type=Path)
    args = p.parse_args()
    if args.corpus:
        with closing(CorpusStore(args.corpus)) as store:
            check(read(args.report), store)
    else:
        check(read(args.report))
