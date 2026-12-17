"""Run a versioned Golden Case suite or replay a historical v3 evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sqlite3
import sys
from contextlib import nullcontext
from importlib.resources import files
from pathlib import Path

from agentic_recipe.recipe_agent_v3.recipe_agent.llm import LLMConfig
from agentic_recipe.recipe_agent_v3.recipe_agent.runtime import (
    add_runtime_args,
    resolve_mode,
    runtime,
)

from .cases import ROOT, SUITES, check_catalog, digest, load_cases
from .replay import CandidateTape
from .reporter import compare_cases, diff_snapshot, markdown, save, snapshot
from .runner import evaluate


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["fixed", "fts", "full", "corpus"])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--suite", choices=sorted(SUITES))
    group.add_argument("--cases", type=Path, help="JSON、JSONL 或同一模式的一组 JSONL 所在目录")
    group.add_argument("--validate", action="store_true", help="校验全部 v1 题单和数据划分")
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--record-candidates", type=Path, help="录制示例库逐轮候选和判定")
    replay.add_argument("--replay-candidates", type=Path, help="用固定候选核对逐轮决策，不打开 SQLite")
    parser.add_argument("--report", type=Path, default=Path("agent_eval_report.json"))
    parser.add_argument("--markdown", type=Path, help="另外输出简短的 Markdown 摘要")
    parser.add_argument("--snapshot", type=Path, help="另外保存逐轮失败断言快照")
    parser.add_argument("--baseline", type=Path, help="同题单的完整报告或逐轮快照")
    parser.add_argument("--gate", choices=["strict", "no-regressions"], default="strict")
    parser.add_argument("--case-id", help="只回放指定的一个场景")
    parser.add_argument("--max-cases", "--max_cases", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, help="限制每次检索在过滤前的候选上限")
    parser.add_argument("--deterministic", action="store_true", help="显式使用贪心解码（默认）")
    add_runtime_args(parser)
    args = parser.parse_args(argv)
    if (args.k is not None and args.k <= 0) or args.max_cases < 0:
        parser.error("--k 必须为正，--max-cases 不能为负")
    if args.gate == "no-regressions" and not args.baseline:
        parser.error("--gate no-regressions 需要提供 --baseline 快照")
    return parser, args


def run(parser, args):
    requested = resolve_mode(parser, args, None)
    if requested == "corpus" and not args.cases:
        raise ValueError("下厨房模式需要 --cases 指定与索引版本对应的题单")
    if requested == "full" and not args.cases:
        raise ValueError("完整模式需要为自己的库提供 --cases")
    suite = "custom" if args.cases else args.suite or requested or "fixed"
    path = args.cases or SUITES[suite]
    destinations = [
        p.resolve() for p in (args.report, args.markdown, args.snapshot, args.record_candidates) if p
    ]
    protected = {path.resolve(), args.baseline.resolve() if args.baseline else None}
    if args.replay_candidates:
        protected.add(args.replay_candidates.resolve())
    if len(set(destinations)) != len(destinations) or any(
        p in protected or ROOT.resolve() in p.parents or (path.is_dir() and path.resolve() in p.parents)
        for p in destinations
    ):
        raise ValueError("输出路径不能重复或覆盖题单及基线")
    spec = load_cases(path)
    mode = requested or spec.get("mode", "fixed")
    if mode != spec.get("mode", mode):
        raise ValueError("指定模式与题单模式不符")
    if spec.get("split") == "holdout" and args.gate != "strict":
        raise ValueError("留出集不能使用已知失败豁免")
    if args.case_id:
        spec["cases"] = [c for c in spec["cases"] if c["id"] == args.case_id]
        if not spec["cases"]:
            raise ValueError(f"未知场景 {args.case_id}")
    if args.max_cases:
        spec["cases"] = spec["cases"][: args.max_cases]
    config = {
        "suite": suite,
        "mode": mode,
        "schema_version": spec.get("schema_version", "legacy"),
        "split": spec.get("split", "legacy"),
        "dataset_version": spec.get("dataset_version", "legacy"),
        "cases_sha256": digest(spec["cases"]),
        "seed": args.seed,
        "candidate_limit": args.k,
        "max_cases": args.max_cases,
    }
    if mode == "fts":
        recipes = files("agentic_recipe.recipe_agent_v3.recipe_agent").joinpath("demo_recipes.json")
        config["recipes_sha256"] = hashlib.sha256(recipes.read_bytes()).hexdigest()
    if mode == "fixed":
        config["fixtures_sha256"] = digest(spec.get("candidates", []))
    random.seed(args.seed)
    cfg = LLMConfig(router_max_new_tokens=256, selector_max_new_tokens=256)
    if args.deterministic:
        cfg.router_do_sample = cfg.selector_do_sample = False
    if (args.record_candidates or args.replay_candidates) and mode != "fts":
        raise ValueError("录制与逐轮回放仅支持示例库 FTS 模式")
    offline = mode == "fixed" or args.replay_candidates
    if (offline or args.record_candidates) and (args.agent_model or os.getenv("RECIPE_AGENT_MODEL")):
        raise ValueError("固定候选和录制回放不执行 MLX 决策，请移除模型参数和 RECIPE_AGENT_MODEL")
    context = nullcontext((None, None, None)) if offline else runtime(mode, args)
    with context as (store, tokenizer, model):
        if mode == "corpus":
            config.update(
                knowledge_version=store.knowledge_version,
                retriever=store.method,
                index_version=store.index_version,
            )
        if args.record_candidates or args.replay_candidates:
            store = CandidateTape(config, store=store, path=args.replay_candidates)
        report = evaluate(
            spec, mode=mode, store=store, tokenizer=tokenizer, model=model, cfg=cfg, limit=args.k
        )
        if isinstance(store, CandidateTape):
            store.finish(args.record_candidates)
            if args.replay_candidates:
                config = {**config, "candidate_source": "replay"}
    report["config"] = config
    if args.baseline:
        previous = json.loads(args.baseline.read_text(encoding="utf-8"))
        if not isinstance(previous, dict):
            raise ValueError("基线格式错误")
        compare = diff_snapshot if args.gate == "no-regressions" else compare_cases
        report["comparison"] = compare(previous, report)

    summary = report["summary"]
    passed = summary["failed_turns"] == 0
    if args.gate == "no-regressions":
        passed = not report["comparison"]["regressions"]
    report["gate"] = {"policy": args.gate, "passed": passed}
    save(report, args.report)
    if args.snapshot:
        save(snapshot(report), args.snapshot)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown(report), encoding="utf-8")

    for case in report["cases"]:
        for i, t in enumerate(case["turns"], 1):
            if t["issues"]:
                print(
                    case["id"],
                    f"第 {i} 轮",
                    " · ".join(f"{e['stage']}/{e['check']} {e['message']}" for e in t["issues"]),
                    file=sys.stderr,
                )
    print(
        f"{suite}  对话 {summary['passed_cases']}/{summary['cases']}  "
        f"轮次 {summary['passed_turns']}/{summary['turns']}  "
        f"检索 {summary['retrieval_calls']}  FTS {summary['fts_calls']}  向量 {summary['vector_calls']}"
    )
    if diff := report.get("comparison"):
        print("修复", ", ".join(diff["fixed"]) or "无", "  退化", ", ".join(diff["regressions"]) or "无")
    if args.gate == "no-regressions":
        print("CI 仅检查新增失败，严格验收失败轮次", summary["failed_turns"])
    print(f"报告  {args.report}")
    return int(not passed)


def main(argv: list[str] | None = None) -> int:
    parser, args = parse_args(argv)
    try:
        if args.validate:
            counts = check_catalog()
            for name, count in counts.items():
                print(name, count)
            print("校验通过", sum(counts.values()), "个场景")
            return 0
        return run(parser, args)
    except (OSError, KeyError, ImportError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.error(str(exc))
