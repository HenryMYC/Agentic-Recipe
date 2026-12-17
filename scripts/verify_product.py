"""Check the offline performance artifacts without requiring model weights in CI."""

import json
from pathlib import Path

from agentic_recipe.RAG.corpus import file_hash
from scripts.bench_product import QUERIES, summarize

ROOT = Path("docs/reports")


def read(name):
    return json.loads((ROOT / ("phase4-" + name + ".json")).read_text())


def verify():
    study = read("agent")
    digest = file_hash(Path("scripts/bench_product.py"))
    if set(study["edits"]) != set("RCDE"):
        raise ValueError("missing edit runs")
    for arm, rows in study["edits"].items():
        if len(rows) != 12 or [(r["id"], r["deny"]) for r in rows] != [
            (r["id"], r["deny"]) for r in study["edits"]["R"]
        ]:
            raise ValueError("unpaired edits " + arm)
        if any(r["passed"] and r["status"] != ("no_solution" if r["deny"] else "ok") for r in rows):
            raise ValueError("edit outcome mismatch")
    for name in ("http", "mlx", "encode"):
        data = read(name)
        if data["bench_sha256"] != digest:
            raise ValueError("benchmark script changed, rerun " + name)
        if name == "encode":
            if set(data["times"]) != {"0", "1", "4", "8"} or data["queries"] != 12:
                raise ValueError("incomplete encoding report")
            for v in data["times"].values():
                if len(v["ms"]) != 5 or min(v["ms"]) < 0 or v["min_cosine"] < 0.999:
                    raise ValueError("unexpected embedding drift")
            continue
        if (
            data["index"] != study["index"]
            or data["knowledge"] != study["knowledge"]
            or tuple(data["queries"]) != QUERIES
        ):
            raise ValueError("benchmark inputs changed")
        if data["weights"] != (study["weights"][0] if name == "mlx" else None):
            raise ValueError("benchmark weights changed")
        seen = {}
        for batch in data["batches"]:
            rows = batch["rows"]
            key = batch["parallel"], batch["mode"]
            if key in seen or len(rows) != 24 or summarize(rows, batch["wall_ms"]) != batch["summary"]:
                raise ValueError("benchmark outcome mismatch")
            seen[key] = [r["trace"] for r in rows]
            if key[1] == "replay":
                if seen[key] != seen[key[0], "session"] or any(
                    not r["cache"] or r["tools"] or r["input_tokens"] or r["output_tokens"] for r in rows
                ):
                    raise ValueError("unexpected replay")
        if set(seen) != {(i, m) for i in (1, 4, 8) for m in ("serial", "session", "replay")}:
            raise ValueError("incomplete concurrency matrix")


if __name__ == "__main__":
    verify()
    print("Verified Phase 4 HTTP, replay, encoding and edit runs")
