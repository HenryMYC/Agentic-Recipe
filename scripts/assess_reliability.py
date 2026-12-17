"""Recompute phase 3.8 metrics from fixed public outputs. No ML or raw data required."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from agentic_recipe.RAG.corpus import file_hash
from agentic_recipe.knowledge.catalog import RULE_VERSION
from scripts import eval_knowledge as replay
from scripts.judge_knowledge import messages

ROOT = Path("docs/reports")
REPORT = ROOT / "phase3.8.json"
DRAFT = ROOT / "phase3.8-review.json"
CATALOG = ROOT / "phase3.8-catalog.json"
CHECKS = ROOT / "phase3.8-bounded.json"
PREVIOUS = ROOT / "phase3-bounded.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def judges():
    small, large = {}, {}
    inputs = []
    for proto, old in (("zero", replay.JUDGE), ("few", replay.FEW)):
        few = proto == "few"
        path = ROOT / f"phase3.8-4b-{proto}.json"
        small[proto] = read(old)
        large[proto] = read(path)
        inputs.extend([path, old])
        for run in (small[proto], large[proto]):
            prompt = sha256(json.dumps(messages(few, {})).encode()).hexdigest()
            if (
                run["few_shot"] != few
                or run["prompt_sha256"] != prompt
                or run["labels_sha256"] != file_hash(replay.LABELS)
            ):
                raise ValueError("incompatible grading protocol")
    grades = read(replay.LABELS)["grades"]
    result = {}
    for model, runs, checks in (("0.6B", small, PREVIOUS), ("4B", large, CHECKS)):
        if (
            runs["zero"]["model"] != runs["few"]["model"]
            or runs["zero"]["model"]["model.safetensors"] != read(checks)["model_sha256"]
        ):
            raise ValueError("unexpected judge weights")
        result[model] = {}
        for protocol, run in runs.items():
            predictions = run["predictions"]
            counts = Counter(x for row in predictions.values() for x in row.values())
            result[model][protocol] = {
                **replay.agreement(grades, predictions),
                "histogram": [counts[i] for i in range(4)],
            }
        result[model]["prompt_flips"] = sum(
            (runs["zero"]["predictions"][k][rid] >= 2) != (runs["few"]["predictions"][k][rid] >= 2)
            for k in grades
            for rid in grades[k]
        )
    return result, inputs


def summarize():
    old, new = read(replay.LEGACY), read(replay.REPORT)
    if replay.summarize(old["results"], historical=True) != old or replay.summarize(new["results"]) != new:
        raise ValueError("inconsistent ranking summary")
    labels = read(replay.LABELS)["grades"]
    ranking = {}
    for name, data in (
        ("adaptive", new["results"]["adaptive"]),
        ("3.7", old["results"]["knowledge"]),
        ("3.8", new["results"]["knowledge"]),
    ):
        top = [labels[k][str(row["ids"][0])] for k, row in data["rows"].items()]
        ranking[name] = dict(top1=sum(x >= 2 for x in top), total=len(top), direct=sum(x == 3 for x in top))
    models, inputs = judges()
    skills = {}
    prev, curr = map(read, (PREVIOUS, CHECKS))
    if prev["model_sha256"] == curr["model_sha256"] or any(
        prev[key] != curr[key] for key in ("mode", "data_sha256", "prompts_sha256")
    ):
        raise ValueError("mismatched skill benchmark")
    for arm in "ABCD":
        a, b = prev["rows"][arm], curr["rows"][arm]
        if len(a) != 28 or [r["id"] for r in a] != [r["id"] for r in b]:
            raise ValueError("unpaired skill tasks")
        wins = sum(y["passed"] and not x["passed"] for x, y in zip(a, b))
        losses = sum(x["passed"] and not y["passed"] for x, y in zip(a, b))
        skills[arm] = dict(
            small=sum(x["passed"] for x in a), large=sum(x["passed"] for x in b), wins=wins, losses=losses
        )
    gated = {}
    gate_files = []
    for key, baseline in (("0.6B", prev), ("4B", curr)):
        gate_file = ROOT / f"phase3.8-gated-{key.lower()}.json"
        gate_files.append(gate_file)
        g = read(gate_file)
        ref = baseline["rows"]["D"]
        if (
            g["mode"] != "gated"
            or g["arm"] != "D"
            or any(g[k] != baseline[k] for k in ("data_sha256", "model_sha256"))
        ):
            raise ValueError("wrong feasibility arm")
        if [x["id"] for x in g["rows"]] != [x["id"] for x in ref]:
            raise ValueError("unpaired feasibility tasks")
        skipped = []
        for before, after in zip(ref, g["rows"]):
            if after["calls"] == before["calls"]:
                if any(after[k] != before[k] for k in ("ids", "reason", "route", "passed", "tools")):
                    raise ValueError("unexpected change outside the feasibility gate")
            elif (
                before["calls"] == 1
                and after["calls"] == 0
                and after["reason"] == "empty"
                and after["ids"] == []
            ):
                skipped.append(after["id"])
            else:
                raise ValueError("unexpected model call pattern")
        gated[key] = dict(
            passed=sum(x["passed"] for x in g["rows"]),
            calls_before=sum(x["calls"] for x in ref),
            calls_after=sum(x["calls"] for x in g["rows"]),
            skipped=skipped,
        )
    meta = read(DRAFT)
    kb = read(CATALOG)
    if (
        meta["policy"] != RULE_VERSION
        or kb["rules"] != RULE_VERSION
        or kb["corpus"] != meta["index"]
        or meta["cases"] != read(ROOT / "phase3.6-candidates.json")["sha256"]
        or meta["labels"] != file_hash(replay.LABELS)
        or meta["counts"] != {"task": 250, "pair": sum(map(len, labels.values()))}
    ):
        raise ValueError("review or knowledge snapshot mismatch")
    paths = [
        *inputs,
        *gate_files,
        PREVIOUS,
        CHECKS,
        replay.REPORT,
        replay.LEGACY,
        DRAFT,
        CATALOG,
        replay.LABELS,
    ]
    return dict(
        status="development_only",
        fingerprints={p.name: file_hash(p) for p in paths},
        models=models,
        skills=skills,
        gated=gated,
        ranking=ranking,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = summarize()
    if args.write:
        REPORT.write_text(json.dumps(result, indent=2) + "\n")
    elif read(REPORT) != result:
        raise ValueError("metrics or artifacts changed")
    print(json.dumps({k: v for k, v in result.items() if k != "fingerprints"}, indent=2))
