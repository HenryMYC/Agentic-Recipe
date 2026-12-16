"""Paired, offline, single-process interventions on the real corpus agent."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import closing, nullcontext
from copy import copy
from importlib import import_module
from math import ceil
from pathlib import Path
from unittest.mock import patch

from agentic_recipe.evals.cases import digest, load_cases
from agentic_recipe.evals.runner import evaluate
from agentic_recipe.ingredients import ingredient
from agentic_recipe.RAG.corpus import file_hash
from agentic_recipe.RAG.retrieval import CorpusStore

CASES = Path("evals/datasets/experiments/agent36.json")
ARMS = {
    "adaptive": {},
    "lexical": {"retriever": "chinese"},
    "hybrid": {"retriever": "hybrid"},
    "no_title": {"order_by_title": False},
    "no_choices": {"suggestions": False},
    "session_only": {"share_profiles": False},
    "no_resume": {"retain_pending": False},
    "no_planner": {"planner": "ranked"},
    "greedy": {"planner": "greedy"},
    "beam": {"planner": "beam"},
    "exact": {"planner": "exact"},
}


def ranked(skills, rows, pantry, n, request, locked=()):
    """Use the original eligible ranking without inventory optimization."""
    skills.plan = dict(method="ranked", candidates=len(rows))
    return [(row, "") for row in rows[:n]]


def run_arm(spec, base, options):
    config = dict(options)
    store = copy(base)
    store.method = config.pop("retriever", base.method)
    store.order_by_title = config.pop("order_by_title", True)
    store.allow_suggestions = config.pop("suggestions", True)
    planner = config.pop("planner", "auto")
    intervention = nullcontext()
    if planner == "ranked":
        # Scope the intervention to this offline run. Do not bypass source or taboo checks.
        module = import_module(
            "agentic_recipe.recipe_agent_v3.recipe_agent.skills.meal-planning.scripts.run"
        )
        intervention = patch.object(module, "plan", ranked)
        planner = "auto"
    with intervention:
        report = evaluate(spec, mode="corpus", store=store, planner=planner, **config)
    results = {}
    for case in report["cases"]:
        rows = []
        traces = report["traces"][case["id"]]
        for t, trace in zip(case["turns"], traces, strict=True):
            if not trace or trace["status"] == "error":
                raise RuntimeError((case["id"], t["failures"], trace and trace["warnings"]))
            ids = [e["recipe_id"] for e in trace["evidence"]]
            missing = None
            if "covers" in t["expected"].get("output", {}) and ids:
                pantry = t["expected"]["output"]["covers"]
                missing = len(
                    {
                        ingredient(item)
                        for ref in store.references(ids).values()
                        for item in ref["ingredients"]
                        if not any(ingredient(food) in ingredient(item) for food in pantry)
                    }
                )
            rows.append(
                dict(
                    status=trace["status"],
                    ids=ids,
                    missing=missing,
                    ms=trace["ms"],
                    routes=[e["route"] for e in trace["tools"] if "route" in e],
                    errors=[x["stage"] + "." + x["check"] for x in t["issues"]],
                    vectors=t["vector_calls"],
                )
            )
        results[case["id"]] = rows
    return results


def passed(turns):
    return not any(t["errors"] for t in turns)


def summarize(rows, baseline):
    wins = []
    losses = []
    groups = Counter()
    turns = []
    for cid, logs in rows.items():
        group = cid.split("-")[2]
        groups[group] += int(passed(logs))
        if passed(logs) != passed(baseline[cid]):
            (wins if passed(logs) else losses).append(cid)
        turns.extend(logs)
    times = sorted(t["ms"] for t in turns)
    missing = [t["missing"] for t in turns if t["missing"] is not None]
    return dict(
        tasks=len(rows),
        passed=sum(groups.values()),
        by_group=dict(groups),
        turns=len(turns),
        passed_turns=sum(not t["errors"] for t in turns),
        vector_calls=sum(t["vectors"] for t in turns),
        routes=dict(Counter(r for t in turns for r in t["routes"])),
        menu_count=len(missing),
        missing_total=sum(missing),
        p95_ms=times[ceil(len(times) * 0.95) - 1],
        wins=wins,
        losses=losses,
    )


def validate(report):
    spec = load_cases(CASES)
    if (
        report["cases_sha256"] != file_hash(CASES)
        or report["version"] != spec["dataset_version"]
        or report["settings"] != ARMS
        or set(report["results"]) != set(ARMS)
    ):
        raise ValueError("settings or case fingerprint mismatch")
    results = report["results"]
    expected = {case["id"]: len(case["turns"]) for case in spec["cases"]}
    for arm, rows in results.items():
        if {k: len(v) for k, v in rows.items()} != expected or digest(rows) != report["digests"][arm]:
            raise ValueError("unexpected results")
        if report["summary"][arm] != summarize(rows, results["adaptive"]):
            raise ValueError("summary mismatch")
        for logs in rows.values():
            for t in logs:
                if (
                    t["status"] not in ("ok", "clarify", "no_solution")
                    or t["vectors"] < 0
                    or t["ms"] < 0
                    or not isinstance(t["errors"], list)
                    or any(type(i) is not int or i <= 0 for i in t["ids"])
                ):
                    raise ValueError("invalid observation")


def measure(root, device):
    spec = load_cases(CASES)
    if spec["split"] != "dev":
        raise ValueError("interventions require development cases")
    with closing(CorpusStore(root, "adaptive", device=device)) as store:
        store.rank("青菜", "how_to", "hybrid")
        results = {}
        for name, option in ARMS.items():
            results[name] = run_arm(spec, store, option)
            print(name, summarize(results[name], results["adaptive"])["passed"], flush=True)
        return dict(
            cases_sha256=file_hash(CASES),
            version=store.index_version,
            device=store.embedder.device,
            vector_index=json.loads((root / "vectors.json").read_text()),
            settings=ARMS,
            summary={m: summarize(rows, results["adaptive"]) for m, rows in results.items()},
            digests={m: digest(rows) for m, rows in results.items()},
            results=results,
        )


def save(report, path):
    header = dict(report)
    rows = header.pop("results")
    body = json.dumps(header, indent=2)[:-2] + ',\n  "results": {\n'
    body += ",\n".join(
        '    "'
        + m
        + '": {\n'
        + ",\n".join(
            '      "' + k + '": ' + json.dumps(v, separators=(",", ":")) for k, v in results.items()
        )
        + "\n    }"
        for m, results in rows.items()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body + "\n  }\n}\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/xcf"))
    p.add_argument("--device", default="auto")
    p.add_argument("--report", type=Path, default=Path("outputs/agent36.json"))
    p.add_argument("--verify-report", type=Path)
    args = p.parse_args()
    if args.verify_report:
        validate(json.loads(args.verify_report.read_text()))
        print("Verified corpus agent report")
    else:
        if args.report.resolve() == CASES.resolve() or args.root.resolve() in args.report.resolve().parents:
            p.error("report cannot overwrite cases or an index")
        report = measure(args.root, args.device)
        validate(report)
        save(report, args.report)


if __name__ == "__main__":
    main()
