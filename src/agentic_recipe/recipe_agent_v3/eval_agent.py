"""Replay fixed-candidate, SQLite demo or full v3 conversations with the same scorer."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
from importlib.resources import files
import json
from pathlib import Path
import random
import sqlite3
import sys

if not __package__:  # Also support the original standalone script invocation.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agentic_recipe.recipe_agent_v3.recipe_agent.agent import agent_step
from agentic_recipe.recipe_agent_v3.recipe_agent.llm import LLMConfig
from agentic_recipe.recipe_agent_v3.recipe_agent.rag_store import RAGStore
from agentic_recipe.recipe_agent_v3.recipe_agent.renderer import try_parse_agent_json
from agentic_recipe.recipe_agent_v3.recipe_agent.runtime import add_runtime_args, resolve_mode, runtime
from agentic_recipe.recipe_agent_v3.recipe_agent.state import DialogueState


class EvaluationSource:
    """A per-case retrieval boundary. Fixtures are never installed in the live store."""

    def __init__(self, store: RAGStore | None, fixtures: list[dict], limit: int | None):
        self.store = store
        self.fixtures = fixtures
        self.limit = limit
        self.expand_queries = store is None or store.expand_queries
        self.calls = store.calls if store is not None else Counter()

    def search(self, query: str, *, views: set[str], k: int) -> list[dict]:
        if self.store is None:
            self.calls["search"] += 1
            candidates = self.fixtures
        else:
            candidates = self.store.search(query, views=views, k=self.limit or k)
        return candidates[: self.limit] if self.limit else candidates


# Support legacy JSONL cases with nested "checks" as well as the original audit cases.
_ALIASES = {
    "state_pantry_contains": "pantry",
    "state_taboos_contains": "taboos",
    "pending_slots_equals": "pending",
    "dish_count_equals": "count",
    "dishes_unique_names": "unique",
    "output_contains": "reply_contains",
}
_ALLOWED = {
    "pantry",
    "taboos",
    "pending",
    "count",
    "fresh",
    "unique",
    "forbid",
    "must_use",
    "no_false_anchor",
    "retrieve",
    "no_retrieval",
    "min_retrieval_calls",
    "last_task_intent_equals",
    "used_recipe_ids_min_size",
    "reply_contains",
    "recipe_ids",
    "names",
}


def turn_checks(turn: dict) -> dict:
    if not isinstance(turn.get("checks", {}), dict):
        raise ValueError("checks 必须是 JSON 对象")
    checks = {key: value for key, value in turn.items() if key not in {"user", "checks"}}
    checks.update(turn.get("checks", {}))
    checks = {_ALIASES.get(key, key): value for key, value in checks.items()}
    unknown = set(checks) - _ALLOWED
    if unknown:
        raise ValueError(f"未知断言 {sorted(unknown)}")
    return checks


def load_cases(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        data = {"cases": [json.loads(line) for line in raw.splitlines() if line.strip()]}
    else:
        data = json.loads(raw)
        if isinstance(data, list):
            data = {"cases": data}
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list) or not data["cases"]:
        raise ValueError("用例集为空或格式不正确")
    ids = set()
    for i, case in enumerate(data["cases"], start=1):
        if not isinstance(case, dict) or not isinstance(case.get("turns"), list):
            raise ValueError(f"第 {i} 个用例格式不正确")
        cid = case.get("id") or case.get("case_id") or case.get("name") or f"case_{i}"
        if not isinstance(cid, str) or cid in ids or not case.get("turns"):
            raise ValueError(f"{cid} 重复或没有对话轮次")
        case["id"] = cid
        ids.add(cid)
        if any(
            not isinstance(t, dict) or not isinstance(t.get("user"), str) or not t["user"].strip()
            for t in case["turns"]
        ):
            raise ValueError(f"{cid} 存在空输入")
        if any(not turn_checks(t) for t in case["turns"]):
            raise ValueError(f"{cid} 存在没有可计分断言的轮次")
    return data


def check_turn(expected: dict, state: DialogueState, raw: str, before: set[int], calls: int) -> list[str]:
    failures = []
    parsed = try_parse_agent_json(raw)
    dishes = parsed["dishes"] if parsed else []

    def require(ok: bool, message: str) -> None:
        if not ok:
            failures.append(message)

    if raw.lstrip().startswith(("{", "[")) and parsed is None:
        failures.append("返回的菜谱 JSON 无效")
    if "retrieve" in expected:
        require((calls > 0) == expected["retrieve"], f"检索次数为 {calls}")
    if expected.get("no_retrieval"):
        require(calls == 0, "不应检索")
    if "min_retrieval_calls" in expected:
        require(calls >= expected["min_retrieval_calls"], "检索次数不足")
    for key in ("pantry", "taboos"):
        for item in expected.get(key, []):
            require(item in getattr(state, key), f"{key} 未记录{item}")
    if "pending" in expected:
        require(state.pending_slots == set(expected["pending"]), "待补充字段不符")
    if "last_task_intent_equals" in expected:
        require(state.last_task_intent == expected["last_task_intent_equals"], "意图不符")
    if "used_recipe_ids_min_size" in expected:
        require(len(state.used_recipe_ids) >= expected["used_recipe_ids_min_size"], "已用 ID 不足")
    if "reply_contains" in expected:
        require(expected["reply_contains"] in raw, f"输出缺少 {expected['reply_contains']}")
    if "count" in expected:
        require(len(dishes) == expected["count"], f"期望 {expected['count']} 道菜，返回 {len(dishes)} 道")
    if any(
        not isinstance(d, dict)
        or not d.get("name")
        or not isinstance(d.get("recipe_id"), int)
        or not isinstance(d.get("ingredients"), list)
        or not isinstance(d.get("steps"), list)
        for d in dishes
    ):
        return failures + ["菜谱字段或来源 ID 无效"]

    names = [d["name"] for d in dishes]
    ids = [d["recipe_id"] for d in dishes]
    if dishes:
        require(ids == state.last_recipe_ids, "返回 ID 与会话状态不一致")
    if "recipe_ids" in expected:
        require(ids == expected["recipe_ids"], f"返回的菜谱 ID 为 {ids}")
    if "names" in expected:
        require(names == expected["names"], f"返回的菜名为 {names}")
    if expected.get("unique"):
        require(bool(names) and len(names) == len(set(names)), "菜名为空或重复")
    if expected.get("fresh") and dishes:
        require(not before.intersection(ids), "换菜仍包含已用 ID")
    for word in expected.get("forbid", []):
        require(
            not any(word in part for d in dishes for part in [d["name"], *d["ingredients"], *d["steps"]]),
            f"输出包含禁用项{word}",
        )
    for word in expected.get("must_use", []):
        require(any(word in part for d in dishes for part in d["ingredients"]), f"未使用{word}")
    if "no_false_anchor" in expected:
        item = expected["no_false_anchor"]
        for dish in dishes:
            require(
                item not in dish.get("reason", "") or any(item in x for x in dish["ingredients"]),
                f"理由声称使用了不存在的{item}",
            )
    return failures


def evaluate(
    spec: dict,
    *,
    mode: str,
    store: RAGStore | None = None,
    tokenizer=None,
    model=None,
    cfg: LLMConfig | None = None,
    limit: int | None = None,
) -> dict:
    if mode not in ("fixed", "fts", "full") or (mode == "fixed") != (store is None):
        raise ValueError("评测模式与检索库不匹配")
    if not spec.get("cases"):
        raise ValueError("评测集为空")
    if mode == "fixed" and "candidates" not in spec:
        raise ValueError("固定候选模式需要 candidates")
    if mode != "fixed" and "candidates" in spec:
        raise ValueError("真实检索评测不接受固定候选，请使用独立题单")
    reports = []
    for case in spec["cases"]:
        state = DialogueState.from_json(case.get("init_state", {}))
        fixtures = [
            c for c in spec.get("candidates", []) if "pool" not in case or c["recipe_id"] in case["pool"]
        ]
        source = EvaluationSource(store, fixtures, limit)
        logs = []
        for turn in case["turns"]:
            before = set(state.used_recipe_ids)
            counter = source.calls.copy()
            raw = agent_step(state, source, tokenizer, model, user_text=turn["user"], llm_cfg=cfg)
            delta = source.calls - counter
            failures = check_turn(turn_checks(turn), state, raw, before, delta["search"])
            logs.append(
                {
                    "user": turn["user"],
                    "state": state.to_json(),
                    "result": try_parse_agent_json(raw) or raw,
                    "failures": failures,
                    "retrieval_calls": delta["search"],
                    "fts_calls": delta["fts"],
                    "vector_calls": delta["vector"],
                }
            )
        reports.append(
            {
                "id": case["id"],
                "goal": case.get("goal", ""),
                "passed": not any(t["failures"] for t in logs),
                "turns": logs,
            }
        )

    turns = [t for case in reports for t in case["turns"]]
    passed_cases = sum(c["passed"] for c in reports)
    failed_turns = sum(bool(t["failures"]) for t in turns)
    summary = {
        "mode": mode,
        "cases": len(reports),
        "passed_cases": passed_cases,
        "pass_rate_case": passed_cases / len(reports),
        "turns": len(turns),
        "passed_turns": len(turns) - failed_turns,
        "failed_turns": failed_turns,
        "pass_rate_turn": (len(turns) - failed_turns) / len(turns),
        "failed_assertions": sum(len(t["failures"]) for t in turns),
        **{key: sum(t[key] for t in turns) for key in ("retrieval_calls", "fts_calls", "vector_calls")},
    }
    return {"summary": summary, "cases": reports}


def compare_cases(old: dict, new: dict) -> dict:
    def inputs(report):
        return {c["id"]: [t["user"] for t in c["turns"]] for c in report["cases"]}

    if inputs(old) != inputs(new):
        raise ValueError("基线与本次评测的用例 ID 或问题不一致")
    previous = {c["id"] for c in old["cases"] if c["passed"]}
    current = {c["id"] for c in new["cases"] if c["passed"]}
    return {
        "baseline_passed": len(previous),
        "fixed": sorted(current - previous),
        "regressions": sorted(previous - current),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["fixed", "fts", "full"])
    parser.add_argument("--cases", type=Path, help="JSON 或旧版 JSONL 用例")
    parser.add_argument("--report", type=Path, default=Path("agent_eval_report.json"))
    parser.add_argument("--baseline", type=Path, help="比较同题单的旧版报告")
    parser.add_argument("--max-cases", "--max_cases", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, help="限制每次检索在过滤前的候选上限")
    parser.add_argument("--deterministic", action="store_true", help="显式使用贪心解码（默认）")
    add_runtime_args(parser)
    args = parser.parse_args(argv)
    mode = resolve_mode(parser, args, "fixed")
    if args.k is not None and args.k <= 0 or args.max_cases < 0:
        parser.error("--k 必须为正，--max-cases 不能为负")
    if mode == "full" and not args.cases:
        parser.error("完整模式需要为自己的库提供 --cases")
    path = args.cases or Path("docs/examples") / (
        "dialogue-cases.json" if mode == "fixed" else "fts-cases.json"
    )
    if args.report.resolve() in {path.resolve(), args.baseline.resolve() if args.baseline else None}:
        parser.error("报告不能覆盖题单或基线")
    try:
        spec = load_cases(path)
        if args.max_cases:
            spec["cases"] = spec["cases"][: args.max_cases]
        random.seed(args.seed)
        cfg = LLMConfig(router_max_new_tokens=256, selector_max_new_tokens=256)
        if args.deterministic:
            cfg.router_do_sample = cfg.selector_do_sample = False
        context = nullcontext((None, None, None)) if mode == "fixed" else runtime(mode, args)
        with context as (store, tokenizer, model):
            report = evaluate(
                spec, mode=mode, store=store, tokenizer=tokenizer, model=model, cfg=cfg, limit=args.k
            )
        report["config"] = {
            "cases_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "seed": args.seed,
            "candidate_limit": args.k,
            "max_cases": args.max_cases,
        }
        if mode == "fts":
            recipes = files("agentic_recipe.recipe_agent_v3.recipe_agent").joinpath("demo_recipes.json")
            report["config"]["recipes_sha256"] = hashlib.sha256(recipes.read_bytes()).hexdigest()
        if args.baseline:
            previous = json.loads(args.baseline.read_text(encoding="utf-8"))
            report["comparison"] = compare_cases(previous, report)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, KeyError, ImportError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.error(str(exc))

    for case in report["cases"]:
        if not case["passed"]:
            print(case["id"], [msg for t in case["turns"] for msg in t["failures"]], file=sys.stderr)
    summary = report["summary"]
    print(
        f"{mode}  对话 {summary['passed_cases']}/{summary['cases']}  "
        f"轮次 {summary['turns'] - summary['failed_turns']}/{summary['turns']}  "
        f"检索 {summary['retrieval_calls']}  FTS {summary['fts_calls']}  向量 {summary['vector_calls']}"
    )
    if "comparison" in report:
        diff = report["comparison"]
        print("修复", ", ".join(diff["fixed"]) or "无", "  退化", ", ".join(diff["regressions"]) or "无")
    print(f"报告  {args.report}")
    return int(summary["failed_turns"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
