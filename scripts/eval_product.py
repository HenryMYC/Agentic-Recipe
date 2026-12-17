"""Phase 4 offline study. Never serve the unconstrained A/B baselines to users."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing, ExitStack
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import platform
from time import perf_counter

from agentic_recipe.RAG.corpus import file_hash
from agentic_recipe.RAG.retrieval import CorpusStore
from agentic_recipe.evals.cases import load_cases
from agentic_recipe.evals.graders import grade_output, Observation
from agentic_recipe.evals.runner import evaluate
from agentic_recipe.ingredients import normalized
from agentic_recipe.knowledge.catalog import title_key
from agentic_recipe.recipe_agent_v3.recipe_agent.agent import _final_dish_obj_from_candidate
from agentic_recipe.recipe_agent_v3.recipe_agent.context import (
    extract_dish_query,
    extract_pantry_from_text,
    is_howto_query,
)
from agentic_recipe.recipe_agent_v3.recipe_agent.decisions import compact
from agentic_recipe.recipe_agent_v3.recipe_agent.food_filter import canonical_food
from agentic_recipe.recipe_agent_v3.recipe_agent.generator import LocalGenerator
from agentic_recipe.recipe_agent_v3.recipe_agent.harness import run_turn, DialogueState

CASES = Path("evals/datasets/experiments/agent36.json")
DEFAULT = Path("docs/reports/phase4-agent.json")
# Phase 4 was published at a55f15e. Validate that exact file against the
# original cases, independently of the current version's source fingerprint.
ARCHIVE_SHA = "4df0c77b4d6a4913e718445b3c1a53baa0af2b9bab9c75dc708c2858db4d2020"
ROOT = Path("src/agentic_recipe/recipe_agent_v3/recipe_agent")
MODES = ("frozen", "live")
FULL = "RCDE"


def fingerprint():
    src = Path("src/agentic_recipe")
    paths = [
        CASES,
        Path("scripts/eval_product.py"),
        src / "ingredients.py",
        ROOT / "demo_recipes.json",
        *(src / "knowledge").glob("*.py"),
        *(src / "RAG").glob("*.py"),
        *(src / "evals").glob("*.py"),
        *(p for p in ROOT.glob("*.py") if p.stem not in {"api", "sessions", "telemetry", "runtime"}),
        *(p for p in (ROOT / "skills").rglob("*") if p.suffix in {".py", ".md", ".json"}),
    ]
    return {p.as_posix(): file_hash(p) for p in sorted(paths)}


def digest(obj):
    return sha256(compact(obj).encode()).hexdigest()


class Pool:
    """Key by actual request, including views and K. Never cache validation reads."""

    def __init__(self, store):
        self.store, self.pool, self.recording = store, {}, True
        self.calls = Counter()

    def __getattr__(self, name):
        return getattr(self.store, name)

    def search(self, query, *, views, k):
        key = (query, tuple(sorted(views)), k)
        if key not in self.pool:
            if not self.recording:
                raise ValueError("unrecorded query")
            self.pool[key] = self.store.search(query, views=views, k=k)
        return deepcopy(self.pool[key])

    def manifest(self):
        return {
            digest(k): dict(
                ids=[r["recipe_id"] for r in rows],
                suggestions=[r["recipe_id"] for r in getattr(rows, "suggestions", [])],
                content=digest([rows, getattr(rows, "suggestions", [])]),
            )
            for k, rows in self.pool.items()
        }


def basic(out, rows, expected_titles):
    """Shared title/count and ingredient checks only. No evidence credit here."""
    names = {row[0] for row in rows}
    foods = [normalized(x) for _, ingredients in rows for x in ingredients]
    return (
        len(names) == len(rows) == out["dish_count"]
        and (not expected_titles or all(title_key(x) in expected_titles for x in names))
        and all(any(normalized(x) in f for f in foods) for x in out.get("covers", []))
        and not any(x in compact(rows) for x in out.get("must_exclude", []))
    )


def targets(store, case):
    out = case["turns"][0]["expected"]["output"]
    return {title_key(r["name"]) for r in store.references(out.get("acceptable_recipe_ids", [])).values()}


def unprotected(arm, store, case, gen):
    turn = case["turns"][0]
    text, out = turn["user"], turn["expected"]["output"]
    expected_titles = targets(store, case)
    start = perf_counter()
    candidates = []
    if arm == "A":
        prompt = "仅输出 JSON 数组，每道菜为 [菜名,食材字符串数组]，不用写步骤。严格满足用户要求。\n" + text
    else:
        if is_howto_query(text):
            candidates = store.search(extract_dish_query(text), views={"how_to", "keyword"}, k=12)
        else:
            q = " ".join(canonical_food(x) for x in extract_pantry_from_text(text))
            candidates = store.search(q, views={"ingredient"}, k=24)
        prompt = (
            "从下列菜谱中选择符合要求的菜。只输出 JSON 数字 ID 数组，不解释，不重复菜名。\n"
            + text
            + "\n"
            + compact([[c["recipe_id"], c["dish"], c["ingredients"][:8]] for c in candidates])
        )
    result = gen.generate(prompt, [])
    latency = round(1000 * (perf_counter() - start), 2)
    ids, rows, issues = [], [], []
    try:
        value = json.loads(result["text"])
        if type(value) is not list or len(value) > 4:
            raise ValueError
        if arm == "A":
            if not all(
                type(r) is list
                and len(r) == 2
                and isinstance(r[0], str)
                and r[0]
                and type(r[1]) is list
                and r[1]
                and all(isinstance(x, str) for x in r[1])
                for r in value
            ):
                raise ValueError
            rows = value
        else:
            if not all(type(x) is int for x in value):
                raise ValueError
            ids = value
            by_id = {c["recipe_id"]: c for c in candidates}
            if set(ids) - by_id.keys():
                issues.append("unknown_id")
            else:
                refs = store.references(ids)
                rows = [(refs[r]["name"], refs[r]["ingredients"]) for r in ids]
                dishes = [_final_dish_obj_from_candidate(by_id[i], reason="RAG") for i in ids]
                obs = Observation(
                    compact({"dishes": dishes}),
                    dict(last_recipe_ids=ids),
                    set(),
                    events=[dict(ids=list(by_id))],
                    evidence=refs,
                    corpus=True,
                )
                issues += [e.check for e in grade_output(out, obs)]
    except (ValueError, TypeError):
        issues.append("format")
    return dict(
        id=case["id"],
        basic=basic(out, rows, expected_titles),
        passed=not issues if arm == "B" else None,
        issues=issues,
        ids=ids,
        ms=latency,
        calls=1,
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
        response_hash=digest(result["text"]),
        retrieved=[r["recipe_id"] for r in candidates] if arm == "B" else None,
    )


def full_run(store, spec, arm, gen):
    store.generator = gen
    store.skill_guidance = arm != "C"
    report = evaluate(spec, mode="corpus", store=store)
    rows = []
    for case, record in zip(spec["cases"], report["cases"], strict=True):
        cid = case["id"]
        traces = report["traces"][cid]
        if any(t is None for t in traces):
            raise RuntimeError("missing trace " + cid)
        turns = record["turns"]
        first = turns[0]
        checks = None
        if case["group_id"] in ("X36-dish", "X36-menu"):
            refs = store.references(first["state"]["last_recipe_ids"])
            checks = basic(
                case["turns"][0]["expected"]["output"],
                [(v["name"], v["ingredients"]) for v in refs.values()],
                targets(store, case),
            )
        decisions = [x for t in traces for x in t["decisions"]]
        tools = [x for t in traces for x in t["tools"]]
        rows.append(
            dict(
                id=cid,
                passed=record["passed"],
                basic=checks,
                issues=[
                    f"{i + 1}.{x['stage']}.{x['check']}" for i, t in enumerate(turns) for x in t["issues"]
                ],
                ids=turns[-1]["state"]["last_recipe_ids"],
                statuses=[t["status"] for t in traces],
                ms=round(sum(t["ms"] for t in traces), 2),
                decisions=[[x["stage"], x.get("action"), x["outcome"]] for x in decisions],
                tools=len(tools),
                tool_errors=sum(x["outcome"] != "ok" for x in tools),
                retrieved=[i for e in first["events"] for i in e["ids"]],
                suggestions=(first["state"]["pending_search"] or {}).get("ids", []),
                **{
                    k: sum(t["model"][k] for t in traces)
                    for k in ("input_tokens", "output_tokens", "calls")
                },
            )
        )
    return rows


def edits(store):
    # Deterministic sample of materialized transformations. No source text in report.
    result = []
    pairs = store.catalog.db.execute("SELECT rid,old,new FROM substitution ORDER BY rid,old,new LIMIT 6")
    for rid, old, new in pairs.fetchall():
        for deny in (False, True):
            st = DialogueState(
                last_recipe_ids=[rid], index_version=store.index_version, taboos=[new] if deny else []
            )
            turn = run_turn(st, store, user_text=f"把{old}换成{new}")
            ok = (
                (turn.status == "no_solution" and not turn.adaptation)
                if deny
                else (
                    turn.status == "ok"
                    and bool(turn.adaptation)
                    and turn.evidence[0]["recipe_id"] == rid
                    and turn.adaptation["added"] == new
                    and turn.adaptation["removed"] == old
                )
            )
            result.append(
                dict(
                    id=rid,
                    deny=deny,
                    passed=ok,
                    status=turn.status,
                    warnings=turn.warnings,
                    **turn.trace["model"],
                )
            )
    return result


def metrics(rows, labels):
    common = [r for r in rows if r["basic"] is not None]
    decisions = [d for r in rows for d in r.get("decisions", [])]
    latency = sorted(r["ms"] for r in rows)
    dish = [r for r in common if labels.get(r["id"]) and r.get("retrieved") is not None]
    return dict(
        tasks=len(rows),
        strict=sum(r["passed"] for r in rows) if rows[0]["passed"] is not None else None,
        common_strict=sum(r["passed"] for r in common) if common[0]["passed"] is not None else None,
        basic=sum(r["basic"] for r in common),
        basic_n=len(common),
        dish_hit=sum(bool(set(r["retrieved"]) & set(labels[r["id"]])) for r in dish) if dish else None,
        dish_n=len(dish),
        routes=sum(d[0] == "route" for d in decisions),
        conflicts=sum(d[-1] == "intent_conflict" for d in decisions),
        failures=sum(d[-1] not in ("ok", "intent_conflict") for d in decisions),
        selections=sum(d[0] == "select" for d in decisions),
        p50=latency[ceil(len(rows) * 0.5) - 1],
        p95=latency[ceil(len(rows) * 0.95) - 1],
        **{
            k: sum(r.get(k, 0) for r in rows)
            for k in ("tools", "tool_errors", "calls", "input_tokens", "output_tokens")
        },
    )


def summarize(data, *, archived=False):
    cases = json.loads(CASES.read_text())
    labels = {c["case_id"]: c["turns"][0]["expected"]["output"].get("acceptable_recipe_ids") for c in cases}
    if archived:
        if data["inputs"][CASES.name] != file_hash(CASES):
            raise ValueError("changed archive cases")
    elif data["inputs"] != fingerprint():
        raise ValueError("changed runtime or cases, rerun the current study")
    if data["index"] != cases[0]["dataset_version"]:
        raise ValueError("changed inputs")
    summary = {}
    for mode in MODES:
        arms = data["runs"][mode]
        for arm in "RBCDE" if mode == "frozen" else "RABCDE":
            rows = arms[arm]
            if [r["id"] for r in rows] != [
                c["case_id"] for c in cases if arm in FULL or c["group_id"] in ("X36-dish", "X36-menu")
            ]:
                raise ValueError("case mismatch")
            if mode == "frozen":
                pool = {r["id"]: r["retrieved"] for r in arms["R"]}
                if any(r["retrieved"] != pool[r["id"]] for r in rows):
                    raise ValueError("unpaired candidates")
            summary[mode + "-" + arm] = metrics(rows, labels)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--python", default="outputs/phase3/llm/bin/python")
    p.add_argument("--small", type=Path, default=Path("outputs/phase3/model"))
    p.add_argument("--large", type=Path, default=Path("outputs/phase38/model"))
    p.add_argument("--corpus", type=Path, default=Path("outputs/xcf"))
    p.add_argument("--knowledge", type=Path, default=Path("outputs/knowledge"))
    args = p.parse_args()
    archived = args.out.resolve() == DEFAULT.resolve()
    if args.verify:
        if archived and file_hash(args.out) != ARCHIVE_SHA:
            raise ValueError("changed Phase 4 archive")
        data = json.loads(args.out.read_text())
        if summarize(data, archived=archived) != data["summary"]:
            raise ValueError("metrics changed")
        print("Verified paired development runs")
        return
    if archived:
        p.error("Phase 4 is archived. Specify a fresh --out path.")
    spec = load_cases(CASES)
    common = [c for c in spec["cases"] if c["group_id"] in ("X36-dish", "X36-menu")]
    with closing(CorpusStore(args.corpus, "adaptive", knowledge_dir=args.knowledge)) as store:
        pool = Pool(store)
        evaluate(spec, mode="corpus", store=pool)
        pool.recording = False
        data = dict(
            inputs=fingerprint(),
            index=store.index_version,
            knowledge=store.knowledge_version,
            weights=[file_hash(m / "model.safetensors") for m in (args.small, args.large)],
            python=platform.python_version(),
            machine=platform.machine(),
            pool=pool.manifest(),
            vectors=file_hash(args.corpus / "recipes.faiss"),
            runs={},
            edits={},
        )
        for mode, source in zip(MODES, (pool, store), strict=True):
            runs = data["runs"][mode] = {}
            for arms, path in (
                ("R", None),
                ("BCD" if mode == "frozen" else "ABCD", args.small),
                ("E", args.large),
            ):
                with ExitStack() as stack:
                    gen = stack.enter_context(LocalGenerator(path, args.python, 30)) if path else None
                    for arm in arms:
                        if arm in FULL:
                            rows = full_run(source, spec, arm, gen)
                            if mode == "live":
                                data["edits"][arm] = edits(source)
                        else:
                            rows = [unprotected(arm, source, c, gen) for c in common]
                        runs[arm] = rows
                        print(
                            mode,
                            arm,
                            sum(bool(r["passed"]) for r in rows),
                            Counter(d[-1] for r in rows for d in r.get("decisions", [])),
                            flush=True,
                        )
                        args.out.with_suffix(".partial").write_text(compact(data))
        data["summary"] = summarize(data)
        args.out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
