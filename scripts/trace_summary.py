"""Aggregate redacted HTTP events. Replays count towards HTTP latency only."""

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path


def summarize(events):
    chat = [r for r in events if r["route"] == "/chat"]
    turns = [r for r in chat if not r["replay"] and "status" in r]
    success = sum(r["status"] == "ok" for r in turns)
    times = sorted(r["elapsed_ms"] for r in chat)

    def pct(p):
        return times[ceil(len(times) * p) - 1] if times else None

    calls = sum(r["tool_calls"] for r in turns)
    tool_ok = sum(r["tool_successes"] for r in turns)
    complete = all(r["usage_complete"] for r in turns)
    prices = [r["estimated_usd"] for r in turns]
    causes = Counter(r["cause"] for r in turns if r.get("cause"))
    for r in chat:
        if r["http_status"] >= 400:
            causes["http_" + str(r["http_status"])] += 1
    return dict(
        http_chat=len(chat),
        http_status=dict(Counter(str(r["http_status"]) for r in chat)),
        p50_ms=pct(0.5),
        p95_ms=pct(0.95),
        replays=sum(r["replay"] for r in chat),
        turns=len(turns),
        statuses=dict(Counter(r["status"] for r in turns)),
        causes=dict(causes),
        tool_calls=calls,
        tool_successes=tool_ok,
        tool_success_rate=round(tool_ok / calls, 5) if calls else None,
        model_outcomes=dict(Counter(d["outcome"] for r in turns for d in r["decisions"])),
        usage_complete=complete,
        estimated_usd_per_ok_turn=sum(prices) / success
        if success and complete and None not in prices
        else None,
        **{k: sum(r["model"][k] for r in turns) for k in ("calls", "input_tokens", "output_tokens")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    with args.path.open(encoding="utf-8") as events:
        print(json.dumps(summarize(map(json.loads, events)), indent=2))
