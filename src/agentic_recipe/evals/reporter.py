"""Aggregate assertions by turn and case; keep snapshots small and comparable."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def summarize(reports: list[dict], mode: str) -> dict:
    turns = [t for c in reports for t in c["turns"]]
    passed = sum(c["passed"] for c in reports)
    failed = sum(bool(t["failures"]) for t in turns)
    summary = {
        "mode": mode,
        "cases": len(reports),
        "passed_cases": passed,
        "pass_rate_case": passed / len(reports),
        "turns": len(turns),
        "passed_turns": len(turns) - failed,
        "failed_turns": failed,
        "pass_rate_turn": (len(turns) - failed) / len(turns),
        "failed_assertions": sum(len(t["failures"]) for t in turns),
        **{key: sum(t[key] for t in turns) for key in ("retrieval_calls", "fts_calls", "vector_calls")},
        "failures_by_stage": dict(Counter(e["stage"] for t in turns for e in t["issues"])),
    }
    for field in ("category", "priority"):
        groups = {}
        for c in reports:
            stats = groups.setdefault(c[field], {"cases": 0, "passed_cases": 0})
            stats["cases"] += 1
            stats["passed_cases"] += c["passed"]
        summary["by_" + field] = groups
    return {"summary": summary, "cases": reports}


def compare_cases(old: dict, new: dict) -> dict:
    def inputs(report):
        return {c["id"]: [t["user"] for t in c["turns"]] for c in report["cases"]}

    if old.get("config", {}).get("schema_version") and old["config"] != new.get("config"):
        raise ValueError("基线与当前的配置或数据指纹不一致")
    if inputs(old) != inputs(new):
        raise ValueError("基线与本次评测的用例 ID 或问题不一致")
    previous = {c["id"] for c in old["cases"] if c["passed"]}
    current = {c["id"] for c in new["cases"] if c["passed"]}
    return {
        "baseline_passed": len(previous),
        "fixed": sorted(current - previous),
        "regressions": sorted(previous - current),
    }


def snapshot(report: dict) -> dict:
    """Record which individual checks failed, including failures inside already red cases."""
    failures = []
    for c in report["cases"]:
        for number, t in enumerate(c["turns"], 1):
            for issue in t["issues"]:
                key = f"{c['id']}/{number}/{issue['stage']}/{issue['check']}"
                if issue["check"] == "exception":
                    key += "/" + issue["message"]
                failures.append(key)
    return {"config": report["config"], "summary": report["summary"], "failures": sorted(failures)}


def diff_snapshot(old: dict, report: dict) -> dict:
    current = snapshot(report)
    if old.get("config") != current["config"] or not isinstance(old.get("failures"), list):
        raise ValueError("快照与本次题单、数据或运行参数不一致，请复核后单独生成快照")
    previous = Counter(old["failures"])
    now = Counter(current["failures"])
    return {
        "fixed": sorted((previous - now).elements()),
        "regressions": sorted((now - previous).elements()),
    }


def save(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        f"### {report['config']['suite']} · {s['mode']} · {report['gate']['policy']}",
        "",
        "| 类别 | 通过 / 对话 |",
        "| --- | ---: |",
    ]
    for label, counts in s["by_category"].items():
        lines.append(f"| {label} | {counts['passed_cases']} / {counts['cases']} |")
    lines.extend(
        [
            "",
            f"对话 {s['passed_cases']}/{s['cases']}，轮次 {s['passed_turns']}/{s['turns']}，失败断言 {s['failed_assertions']}。",
        ]
    )
    if report["gate"]["policy"] == "no-regressions":
        lines.extend(["", "本组只对比新增失败，表格展示严格验收结果。"])
    if diff := report.get("comparison"):
        lines.extend(
            [
                "",
                "修复  " + (", ".join(diff["fixed"]) or "无"),
                "",
                "新增失败  " + (", ".join(diff["regressions"]) or "无"),
            ]
        )
    for c in report["cases"]:
        for number, t in enumerate(c["turns"], 1):
            if t["issues"]:
                checks = ", ".join(sorted({i["stage"] + "/" + i["check"] for i in t["issues"]}))
                lines.append(f"\n- {c['id']} 第 {number} 轮 · {checks}")
    return "\n".join(lines) + "\n"
