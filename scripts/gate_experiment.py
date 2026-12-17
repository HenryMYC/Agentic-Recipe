"""Run the script-advised arm with feasibility checks before model selection."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from scripts.ablate_skills import DATA, decide, grade, summarize, predictor, build_demo_store
from scripts.judge_knowledge import digest


def run(model):
    generate = predictor(model, "bounded")
    generate("回答好", 4, Counter())
    rows = []
    with closing(build_demo_store()) as store:
        for case in json.loads(DATA.read_text(encoding="utf8")):
            row = decide(case["text"], case["avoid"], "D", store, generate, "gated")
            row.update(
                id=case["id"],
                passed=grade(row, case["expected"]),
                correct_route=row["route"] == case["expected"]["route"],
            )
            rows.append(row)
            print(row["id"], row["reason"], row["calls"], flush=True)
    return dict(
        mode="gated",
        arm="D",
        data_sha256=digest(DATA),
        model_sha256=digest(model / "model.safetensors"),
        rows=rows,
        summary=summarize(rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = run(args.model)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report["summary"])
