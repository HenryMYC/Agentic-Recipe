"""Diagnose A/B JSON formatting without rewriting generations or changing the main score."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import re
from collections import Counter

from scripts.eval_product import (
    CASES,
    DEFAULT,
    CorpusStore,
    LocalGenerator,
    digest,
    file_hash,
    load_cases,
    unprotected,
)

OUT = Path("docs/reports/phase4-format.json")


class Diagnostic:
    def __init__(self, generator):
        self.generator = generator

    def generate(self, prompt, options):
        raw = self.generator.generate(prompt, options)
        text = raw["text"]
        self.original = digest(text)
        m = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, flags=re.IGNORECASE | re.DOTALL)
        value = m[1] if m else text
        try:
            obj = json.loads(value)
            typ = type(obj).__name__
            if isinstance(obj, list) and obj:
                typ += "/" + type(obj[0]).__name__
        except ValueError:
            typ = "invalid_json"
        self.shape = ("fenced_" if m else "") + typ
        return {**raw, "text": value}


def analyze(data, report):
    if data["script"] != file_hash(Path(__file__)) or data["study"] != file_hash(report):
        raise ValueError("changed study")
    source = json.loads(report.read_text())
    metrics = {}
    for arm in "AB":
        rows = data["rows"][arm]
        for first, replay in zip(source["runs"]["live"][arm], rows, strict=True):
            if first["id"] != replay["id"] or first["response_hash"] != replay["original"]:
                raise ValueError("unpaired generation")
        metrics[arm] = dict(
            shapes=dict(Counter(r["shape"] for r in rows)),
            basic=sum(r["basic"] for r in rows),
            format=sum("format" in r["issues"] for r in rows),
            strict=sum(r["passed"] for r in rows) if arm == "B" else None,
        )
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    p.add_argument("--study", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--python", default="outputs/phase3/llm/bin/python")
    p.add_argument("--model", type=Path, default=Path("outputs/phase3/model"))
    args = p.parse_args()
    if args.verify:
        data = json.loads(args.out.read_text())
        if data["summary"] != analyze(data, args.study):
            raise ValueError("changed summary")
        return
    spec = load_cases(CASES)
    source = json.loads(args.study.read_text())
    cases = [c for c in spec["cases"] if c["group_id"] in ("X36-dish", "X36-menu")]
    data = dict(study=file_hash(args.study), script=file_hash(Path(__file__)), rows={})
    with (
        closing(CorpusStore("outputs/xcf", "chinese", knowledge_dir="outputs/knowledge")) as store,
        LocalGenerator(args.model, args.python, 30) as model,
    ):
        gen = Diagnostic(model)
        for arm in "AB":
            rows = data["rows"][arm] = []
            for case, prior in zip(cases, source["runs"]["live"][arm], strict=True):
                observed = unprotected(arm, store, case, gen)
                if observed["retrieved"] != prior["retrieved"]:
                    raise ValueError("candidate drift")
                rows.append(
                    dict(
                        id=case["id"],
                        original=gen.original,
                        shape=gen.shape,
                        issues=observed["issues"],
                        passed=observed["passed"],
                        basic=observed["basic"],
                    )
                )
            print(arm, Counter(r["shape"] for r in rows), flush=True)
    data["summary"] = analyze(data, args.study)
    print(data["summary"])
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
