"""A small, stable projection of the turn trace for clients and structured logs."""

from collections import Counter
from contextlib import contextmanager
import json
import logging
from pathlib import Path
from threading import Lock
from time import perf_counter
import math
import os


def rates():
    values = [os.getenv(f"RECIPE_{key}_USD_PER_MILLION") for key in ("INPUT", "OUTPUT")]
    if values == [None, None]:
        return None
    if None in values or not all(math.isfinite(float(v)) and 0 <= float(v) <= 1e6 for v in values):
        raise ValueError("需要同时配置有效的输入和输出单价")
    return tuple(map(float, values))


def summarize(trace, wait_ms, prices):
    model = trace["model"]
    calls = trace["tools"]
    failed = [t for t in calls if t["outcome"] != "ok"]
    cause = None
    if trace["status"] == "error":
        cause = next((w for w in trace["warnings"] if not w.startswith("generator_")), "unknown")
    elif trace["status"] == "no_solution":
        reasons = Counter(x["reason"] for x in trace["filtered"] if x["reason"] != "same_dish")
        cause = reasons.most_common(1)[0][0] if reasons else "no_feasible_result"
    incomplete = any(d["outcome"] in ("timeout", "unavailable") for d in trace["decisions"])
    cost = None
    if prices is not None and not incomplete:
        cost = round(
            (prices[0] * model["input_tokens"] + prices[1] * model["output_tokens"]) / 1_000_000, 10
        )
    return dict(
        intent=trace["intent"],
        status=trace["status"],
        cause=cause,
        skills=trace["skills"],
        ms=trace["ms"],
        wait_ms=round(wait_ms, 3),
        tools=[
            {k: t[k] for k in ("tool", "attempt", "ms", "outcome")} | {"count": len(t.get("ids", []))}
            for t in calls
        ],
        tool_successes=len(calls) - len(failed),
        tool_calls=len(calls),
        filtered=dict(Counter(x["reason"] for x in trace["filtered"])),
        model=model,
        decisions=trace["decisions"],
        usage_complete=not incomplete,
        estimated_usd=cost,
        index_version=trace["index_version"],
        knowledge_version=trace["knowledge_version"],
    )


@contextmanager
def trace_sink(path):
    """One redacted event per completed HTTP operation, including replay and errors."""
    if not path:
        yield None
        return
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.touch(mode=0o600, exist_ok=True)
    with target.open("a", encoding="utf-8", buffering=1) as stream:
        lock = Lock()

        def emit(data):
            try:
                with lock:
                    stream.write(json.dumps(data, ensure_ascii=False) + "\n")
            except OSError:
                # Observability must not convert an already committed turn into a failed response.
                logging.getLogger(__name__).exception("recipe trace write failed")

        yield emit


def http_event(request, code, started):
    trace = getattr(request.state, "trace", {})
    return dict(
        route=request.url.path,
        http_status=code,
        elapsed_ms=round(1000 * (perf_counter() - started), 3),
        replay=getattr(request.state, "replay", False),
        trace_id=getattr(request.state, "trace_id", None),
        **trace,
    )
