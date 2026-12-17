"""In-process ASGI latency and separate batch encoding experiment, local data only."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from functools import lru_cache
import json
from math import ceil
import os
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

from agentic_recipe.RAG.corpus import file_hash

QUERIES = (
    "番茄炒蛋怎么做",
    "家里有黄瓜、番茄和鸡蛋，不吃花生，推荐两道菜",
    "麻婆豆腐怎么做",
    "我有土豆和牛肉，不吃花生，推荐两道菜",
)


def elapsed(start):
    return round((perf_counter() - start) * 1000, 3)


def summarize(rows, wall):
    times = sorted(r["ms"] for r in rows)
    ok = [r for r in rows if r["ok"]]
    prices = [r["usd"] for r in rows if not r["cache"]]
    return dict(
        n=len(rows),
        success=len(ok),
        p50=times[ceil(0.5 * len(times)) - 1],
        p95=times[ceil(0.95 * len(times)) - 1],
        throughput=round(1000 * len(ok) / wall, 2),
        usd_per_success=(sum(prices) / len(ok) if ok and prices and None not in prices else None),
        **{
            k: sum(r[k] for r in rows)
            for k in ("input_tokens", "output_tokens", "tools", "tool_ok", "timeout", "cache", "fallback")
        },
    )


@asynccontextmanager
async def gate(lock):
    if lock:
        async with lock:
            yield
    else:
        yield


async def bench(args):
    import httpx
    from agentic_recipe.recipe_agent_v3.recipe_agent.api import create_app

    os.environ.update(
        RECIPE_MODE="corpus",
        RECIPE_CORPUS_DIR=str(args.corpus),
        RECIPE_KNOWLEDGE_DIR=str(args.knowledge),
        RECIPE_RETRIEVER="chinese",
    )
    for key in ("RECIPE_MEMORY_DB", "RECIPE_USER_TOKENS", "RECIPE_AGENT_MODEL"):
        os.environ.pop(key, None)
    if args.model:
        os.environ.update(RECIPE_AGENT_MODEL=str(args.model), RECIPE_AGENT_PYTHON=args.python)
    start = perf_counter()
    app = create_app()
    async with app.router.lifespan_context(app):
        init = elapsed(start)
        store = app.state.resources[0]
        data = dict(
            index=store.index_version,
            knowledge=store.knowledge_version,
            weights=file_hash(args.model / "model.safetensors") if args.model else None,
            prices=app.state.prices,
            init_ms=init,
            queries=QUERIES,
            batches=[],
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://bench"
        ) as http:

            async def one(batch, i, lock=None, cache=False):
                payload = dict(
                    text=QUERIES[i % len(QUERIES)],
                    session_id=f"{batch}-{i}",
                    request_id="idempotent",
                    expected_version=0,
                )
                stamp = perf_counter()
                try:
                    async with gate(lock):
                        response = await asyncio.wait_for(http.post("/chat", json=payload), timeout=45)
                    response.raise_for_status()
                    r = response.json()
                    trace = r["trace"]
                    model = trace["model"]
                    # A replay returns historical timings and counts. Do not bill those twice.
                    return dict(
                        ms=elapsed(stamp),
                        ok=r["status"] == "ok" and bool(r["menu"]),
                        trace=r["trace_id"],
                        status=r["status"],
                        cache=cache,
                        timeout=not cache
                        and (trace["cause"] == "timeout" or "generator_timeout" in r["warnings"]),
                        fallback=not cache and any(x.startswith("generator_") for x in r["warnings"]),
                        input_tokens=0 if cache else model["input_tokens"],
                        output_tokens=0 if cache else model["output_tokens"],
                        tools=0 if cache else trace["tool_calls"],
                        tool_ok=0 if cache else trace["tool_successes"],
                        usd=0 if cache else trace["estimated_usd"],
                    )
                except (asyncio.TimeoutError, httpx.HTTPError) as exc:
                    return dict(
                        ms=elapsed(stamp),
                        ok=False,
                        trace=None,
                        status=type(exc).__name__,
                        cache=False,
                        timeout=isinstance(exc, asyncio.TimeoutError),
                        fallback=False,
                        input_tokens=0,
                        output_tokens=0,
                        tools=0,
                        tool_ok=0,
                        usd=None,
                    )

            data["first"] = await one("cold", 0)
            for i in range(len(QUERIES)):
                await one("warm", i)
            for parallel in (1, 4, 8):
                original = None
                for mode in ("serial", "session", "replay"):
                    lock = asyncio.Lock() if mode == "serial" else None
                    batch = f"{parallel}-" + ("serial" if lock else "session")
                    rows = []
                    stamp = perf_counter()
                    for offset in range(0, args.n, parallel):
                        rows.extend(
                            await asyncio.gather(
                                *(
                                    one(batch, i, lock, mode == "replay")
                                    for i in range(offset, offset + parallel)
                                )
                            )
                        )
                    duration = elapsed(stamp)
                    if mode == "session":
                        original = [r["trace"] for r in rows]
                    if mode == "replay" and (not all(original) or original != [r["trace"] for r in rows]):
                        raise ValueError("idempotency check failed")
                    data["batches"].append(
                        dict(
                            mode=mode,
                            parallel=parallel,
                            wall_ms=duration,
                            summary=summarize(rows, duration),
                            rows=rows,
                        )
                    )
                    print(parallel, mode, data["batches"][-1]["summary"], flush=True)
                    if mode != "session":
                        for i in range(args.n):
                            await http.post("/reset", json=dict(session_id=f"{batch}-{i}"))
    return data


def encode():
    import numpy as np
    from agentic_recipe.RAG.vectors import Model, ENCODER, model_fingerprint
    from agentic_recipe.ingredients import normalized
    from agentic_recipe.recipe_agent_v3.recipe_agent.context import extract_dish_query

    cases = json.loads(Path("evals/datasets/experiments/agent36.json").read_text())
    texts = [
        normalized(extract_dish_query(c["turns"][0]["user"]))
        for c in cases
        if c["group_id"] == "X36-clarify"
    ]
    start = perf_counter()
    encoder = Model(ENCODER)
    init = elapsed(start)
    first = perf_counter()
    encoder.run([texts[0]])
    cold = elapsed(first)
    data = dict(
        weights=model_fingerprint(ENCODER),
        device=encoder.device,
        init_ms=init,
        first_ms=cold,
        queries=len(texts),
        times={},
    )
    reference = np.concatenate([encoder.run([t]) for t in texts])
    cached = lru_cache(maxsize=32)(lambda t: encoder.run([t]))
    for t in texts:
        cached(t)
    for width in (1, 4, 8, 0):
        times = []
        for _ in range(5):
            start = perf_counter()
            result = np.concatenate(
                [encoder.run(texts[i : i + width]) for i in range(0, len(texts), width)]
                if width
                else [cached(t) for t in texts]
            )
            times.append(elapsed(start))
        sim = float(
            np.min(
                (result * reference).sum(axis=1)
                / (np.linalg.norm(result, axis=1) * np.linalg.norm(reference, axis=1))
            )
        )
        data["times"][str(width)] = dict(ms=times, min_cosine=sim)
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--encode", action="store_true")
    p.add_argument("--python", default="outputs/phase3/llm/bin/python")
    p.add_argument("--model", type=Path)
    p.add_argument("--corpus", type=Path, default=Path("outputs/xcf"))
    p.add_argument("--knowledge", type=Path, default=Path("outputs/knowledge"))
    args = p.parse_args()
    if args.n <= 0 or args.n % 8 or args.n > 240:
        p.error("n 必须是 8 的正整数倍，最多 240")
    data = encode() if args.encode else asyncio.run(bench(args))
    divisor = 1024**2 if sys.platform == "darwin" else 1024
    # Child high-water mark is recorded separately after the MLX worker has exited.
    data.update(
        bench_sha256=file_hash(Path(__file__)),
        python=platform.python_version(),
        machine=platform.machine(),
        system=platform.system(),
        cpu_count=os.cpu_count(),
        rss_mib=[
            round(resource.getrusage(kind).ru_maxrss / divisor, 1)
            for kind in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        ],
    )
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
