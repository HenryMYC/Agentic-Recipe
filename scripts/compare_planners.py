"""Paired solver benchmark. Freeze retrieved rows once per scenario and rotate solver order."""

from contextlib import closing
from hashlib import sha256
from itertools import cycle
from math import ceil
from random import Random
from statistics import mean
from time import perf_counter_ns
from pathlib import Path
import argparse
import json

from agentic_recipe.recipe_agent_v3.recipe_agent.demo import build_demo_store
from agentic_recipe.recipe_agent_v3.recipe_agent.memory import MemoryTurn
from agentic_recipe.recipe_agent_v3.recipe_agent.state import DialogueState
from agentic_recipe.recipe_agent_v3.recipe_agent.tools import Budget, ToolRuntime
from agentic_recipe.recipe_agent_v3.recipe_agent.food_filter import candidate_violates_taboos

METHODS = ("greedy", "beam", "exact")
FOODS = "黄瓜 鸡蛋 番茄 牛肉 土豆 豆腐 香菇 洋葱 青椒 西兰花 鸡翅 鸡胸肉 南瓜 白菜 胡萝卜 香蕉 青菜 燕麦 姜".split()


def scenarios():
    rng = Random(20261216)
    restrictions = cycle(["", "不吃葱", "不吃蒜", "不吃海鲜", "不吃花生"])
    tastes = cycle(["", "喜欢蒜", "不喜欢姜", "喜欢鸡蛋"])
    for i in range(120):
        yield dict(
            pantry=sorted(rng.sample(FOODS, rng.randint(3, 10))),
            size=2 + i % 3,
            context="，".join([next(restrictions), next(tastes)]),
            economy=(i // 3) % 2 == 1,
        )


def compare(store, repeats):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    records = []
    times = {m: [] for m in METHODS}
    for i, case in enumerate(scenarios()):
        tools = ToolRuntime(store, Budget())
        state = DialogueState(pantry=case["pantry"])
        tools.memory = MemoryTurn(state, None, None, tools.index_version)
        tools.memory.apply(state, case["context"], None)
        runs = {}
        with tools.skills.use("menu") as planner:
            with tools.skills.use("search") as search:
                rows, _ = search.find(tools, state, " ".join(state.pantry), kind="pantry", k=48)
            for rep in range(repeats):
                start = (i + rep) % len(METHODS)
                for m in METHODS[start:] + METHODS[:start]:
                    t0 = perf_counter_ns()
                    pairs, stats = planner.solve(
                        rows, state.pantry, case["size"], m, economy=case["economy"]
                    )
                    elapsed = perf_counter_ns() - t0
                    ids = [c["recipe_id"] for c, _ in pairs]
                    if ids:
                        times[m].append(elapsed / 1e6)
                    if (
                        len(set(ids)) not in (0, case["size"])
                        or len(ids) != len(set(ids))
                        or len({r["dish"] for r, _ in pairs}) != len(ids)
                        or any(not a or candidate_violates_taboos(r, state.taboos)[0] for r, a in pairs)
                    ):
                        raise AssertionError((case, m, ids))
                    current = dict(ids=ids, **stats)
                    if runs.setdefault(m, current) != current:
                        raise AssertionError("non-deterministic solver")
        records.append(dict(case=case, pool=[c["recipe_id"] for c in rows], results=runs))
    summary = {}
    for mode in [False, True]:
        all_runs = [r["results"] for r in records if r["case"]["economy"] == mode]
        feasible = [r for r in all_runs if r["exact"]["ids"]]

        def quality(run, mode=mode):
            return (-run["missing"] if mode else 0, run["score"])

        totals = {}
        for m in METHODS:
            if any(bool(r[m]["ids"]) != bool(r["exact"]["ids"]) for r in all_runs):
                raise AssertionError("feasibility mismatch")
            if any(quality(r[m]) > quality(r["exact"]) for r in feasible):
                raise AssertionError("invalid exhaustive reference")
            totals[m] = dict(
                optimal=sum(quality(r[m]) == quality(r["exact"]) for r in feasible),
                **{
                    k: round(mean(r[m][k] for r in feasible), 3)
                    for k in ("score", "covered", "missing", "diverse", "preference", "evaluated")
                },
            )
        summary["economy" if mode else "balanced"] = dict(
            total=len(all_runs), feasible=len(feasible), methods=totals
        )
    latency = {
        k: dict(n=len(xs), p95_ms=round(sorted(xs)[ceil(len(xs) * 0.95) - 1], 4)) for k, xs in times.items()
    }
    return dict(summary=summary, records=records), latency


def snapshot(report):
    records = report["records"]
    example = next(
        r for r in records if r["results"]["greedy"].get("score") != r["results"]["exact"].get("score")
    )
    return dict(
        summary=report["summary"],
        example=example,
        sha256=sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with closing(build_demo_store()) as store:
        report, latency = compare(store, args.repeat)
    for name, data in [
        ("planners", dict(report, latency=latency)),
        ("planners-snapshot", snapshot(report)),
    ]:
        (args.out / (name + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    print(json.dumps(report["summary"], ensure_ascii=False))
    print(latency)
