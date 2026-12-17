"""Replay frozen semantic hits through the real harness, keeping hard gates intact."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from math import log2
from random import Random
from agentic_recipe.RAG.corpus import file_hash
from agentic_recipe.RAG.retrieval import CorpusStore
from agentic_recipe.evals.cases import load_cases
from agentic_recipe.evals.runner import evaluate
from agentic_recipe.ingredients import normalized
from agentic_recipe.recipe_agent_v3.recipe_agent.context import extract_dish_query

CASES = Path("evals/datasets/experiments/agent36.json")
POOL = Path("docs/reports/phase3.7-pool.json")
LABELS = CASES.with_name("relevance37.json")
ARMS = ("chinese", "hybrid", "adaptive", "knowledge")


class Replay(CorpusStore):
    def __init__(self, root, knowledge, queries):
        super().__init__(root, "chinese", suggestions=True, knowledge_dir=knowledge)
        self.method = "adaptive"
        self.queries = queries
        self.seen = set()

    def adaptive(self, query, view, k):
        if view == "how_to" and query in self.queries:
            self.seen.add(query)
            return [(rid, 1 / i) for i, rid in enumerate(self.queries[query][:k], 1)], "semantic"
        return super().adaptive(query, view, k)


def replay(root, knowledge):
    spec = load_cases(CASES)
    data = json.loads(POOL.read_text())
    if file_hash(CASES) != data["cases_sha256"]:
        raise ValueError("case fingerprint mismatch")
    pool = data["pool"]
    turns = {
        c["case_id"]: c["turns"][0]
        for c in json.loads(CASES.read_text())
        if "suggests" in c["turns"][0]["expected"]["output"]
    }
    if turns.keys() != pool.keys():
        raise ValueError("incomplete case pool")
    results = {}
    for arm in ARMS:
        method = arm if arm != "knowledge" else "adaptive"
        queries = {extract_dish_query(t["user"]): pool[cid][method] for cid, t in turns.items()}
        with closing(Replay(root, knowledge if arm == "knowledge" else None, queries)) as store:
            if data["index_version"] != store.index_version:
                raise ValueError("wrong corpus")
            report = evaluate(spec, mode="corpus", store=store)
            if {c["id"] for c in report["cases"]} != {c["case_id"] for c in json.loads(CASES.read_text())}:
                raise ValueError("incomplete run")
            if store.seen != queries.keys():
                raise ValueError("unreplayed queries")
            rows = {}
            for case in report["cases"]:
                cid = case["id"]
                if cid not in pool:
                    continue
                ids = case["turns"][0]["state"]["pending_search"]["ids"]
                label = list(map(normalized, turns[cid]["expected"]["output"]["suggests"]))
                raw = pool[cid][method]
                refs = store.fetch_recipes(raw)
                rank = next((i for i, r in enumerate(raw, 1) if normalized(refs[r].dish) in label), None)
                issues = [
                    f"{i}.{e['stage']}.{e['check']}"
                    for i, t in enumerate(case["turns"])
                    for e in t["issues"]
                ]
                rows[cid] = dict(
                    ids=ids,
                    strict=case["passed"],
                    rank=rank,
                    issues=issues,
                    asked=not case["turns"][0]["state"]["last_recipe_ids"] and bool(ids),
                )
            other = [c["id"] for c in report["cases"] if not c["passed"] and c["id"] not in pool]
            results[arm] = dict(rows=rows, other_failures=other, version=store.knowledge_version)
    return results


def review_forms(root, out):
    """Prepare independent local review. Do not export scores, target titles or rankings."""
    data = json.loads(LABELS.read_text())
    forms = []
    with closing(CorpusStore(root)) as store:
        if data["index_version"] != store.index_version:
            raise ValueError("wrong corpus")
        for c in json.loads(CASES.read_text()):
            cid = c["case_id"]
            if cid not in data["grades"]:
                continue
            ids = list(map(int, data["grades"][cid]))
            refs = store.fetch_recipes(ids)
            for rid in ids:
                ref = refs[rid]
                forms.append(
                    dict(
                        case_id=cid,
                        recipe_id=rid,
                        question=c["turns"][0]["user"],
                        dish=ref.dish,
                        ingredients=ref.ingredients,
                        steps=ref.steps,
                        grade=None,
                        rationale="",
                    )
                )
    out.mkdir(parents=True, exist_ok=False)
    for seed in (1, 2):
        batch = list(forms)
        Random(seed).shuffle(batch)
        with (out / f"review-{seed}.jsonl").open("x", encoding="utf8") as handle:
            for row in batch:
                print(json.dumps(row, ensure_ascii=False), file=handle)


def inspect(results, root):
    with closing(CorpusStore(root)) as store:
        for c in json.loads(CASES.read_text()):
            cid = c["case_id"]
            if cid not in results["adaptive"]["rows"]:
                continue
            t = c["turns"][0]
            rows = [v["rows"][cid] for v in results.values()]
            print(cid, t["user"], t["expected"]["output"]["suggests"], [r["ids"] for r in rows])
            for rid, ref in sorted(
                store.fetch_recipes(list({rid for row in rows for rid in row["ids"]})).items()
            ):
                print(rid, ref.dish, " ".join(ref.ingredients)[:49])


JUDGE = Path("docs/reports/phase3.7-judge.json")
FEW = JUDGE.with_name("phase3.7-few.json")
REPORT = Path("docs/reports/phase3.8-replay.json")
LEGACY = Path("docs/reports/phase3.7.json")
BASE = Path("docs/reports/phase3.6-agent.json")


def dcg(grades):
    return sum((2**g - 1) / log2(i + 2) for i, g in enumerate(grades[:3]))


def metrics(row, grades):
    ids = row["ids"]
    if len(set(ids)) != len(ids) or not 1 <= len(ids) <= 3:
        raise ValueError("invalid shortlist")
    if any(str(i) not in grades for i in ids):
        raise ValueError("unjudged candidate, expand the review pool first")
    scores = [grades[str(i)] for i in ids]
    ideal = dcg(sorted(grades.values(), reverse=True))
    if not ideal:
        raise ValueError("pool lacks a positive example")
    hit = max(scores) >= 2
    graded = hit and row["asked"] and not set(row["issues"]) - {"0.retrieval.suggests"}
    return hit, dcg(scores) / ideal, graded


def agreement(grades, predictions):
    if grades.keys() != predictions.keys() or any(
        grades[k].keys() != predictions[k].keys() for k in grades
    ):
        raise ValueError("incomplete judge coverage")
    pairs = [(g, predictions[k][rid]) for k, vals in grades.items() for rid, g in vals.items()]
    if not pairs or any(type(x) is not int or not 0 <= x <= 3 for pair in pairs for x in pair):
        raise ValueError("invalid grade")
    n = len(pairs)
    tp = sum(a >= 2 and b >= 2 for a, b in pairs)
    fp = sum(a < 2 <= b for a, b in pairs)
    fn = sum(b < 2 <= a for a, b in pairs)
    distance = sum((a - b) ** 2 for a, b in pairs)
    expected = sum((a - b) ** 2 for a, _ in pairs for _, b in pairs) / n
    return dict(
        n=n,
        exact=sum(a == b for a, b in pairs),
        false_pass=fp,
        false_reject=fn,
        precision=round(tp / max(1, tp + fp), 4),
        recall=round(tp / max(1, tp + fn), 4),
        f1=round(2 * tp / max(1, 2 * tp + fp + fn), 4),
        quadratic_kappa=round(1 - distance / expected, 4) if expected else None,
    )


def summarize(results, *, historical=False):
    from agentic_recipe.knowledge.constraints import VERSION
    from agentic_recipe.knowledge.catalog import RULE_VERSION

    if historical:
        VERSION = "90fa525ee897e6c819e5e0ded9a8a949a5f586bbc4a24be2ab85a861ddda87be"
        RULE_VERSION = json.loads(Path("docs/reports/phase3.7-catalog.json").read_text())["rules"]
    base, pool, labels, judge = [json.loads(p.read_text()) for p in (BASE, POOL, LABELS, JUDGE)]
    if (
        base["cases_sha256"] != file_hash(CASES)
        or pool["cases_sha256"] != file_hash(CASES)
        or base["vector_index"]["sha256"] != pool["vectors_sha256"]
        or labels["pool_sha256"] != file_hash(POOL)
        or not base["version"] == labels["index_version"] == pool["index_version"]
        or judge["labels_sha256"] != file_hash(LABELS)
    ):
        raise ValueError("inconsistent experiment inputs")
    few = json.loads(FEW.read_text())
    if few["labels_sha256"] != file_hash(LABELS) or few["model"] != judge["model"]:
        raise ValueError("judge model or input mismatch")
    grades = labels["grades"]
    for cid, values in grades.items():
        available = {i for ids in pool["pool"][cid].values() for i in ids}
        if not set(map(int, values)) <= available:
            raise ValueError("judgment outside retrieval pool")
    baseline = base["results"]["adaptive"]
    if (
        results.keys() != set(ARMS)
        or grades.keys() != pool["pool"].keys()
        or len(grades) != 12
        or len(baseline) != 60
    ):
        raise ValueError("wrong cohort")
    summary = {}
    for arm, run in results.items():
        rows = run["rows"]
        if rows.keys() != grades.keys() or run["version"] != (
            RULE_VERSION if arm == "knowledge" else VERSION
        ):
            raise ValueError("incomplete arm or stale rules")
        if run["other_failures"]:
            raise ValueError("regression outside clarification cases")
        hits = total = strict = graded = 0
        for cid, row in rows.items():
            raw = pool["pool"][cid]["adaptive" if arm == "knowledge" else arm]
            if (
                len(set(raw)) != len(raw)
                or not 1 <= len(raw) <= 80
                or (arm != "chinese" and len(raw) != 80)
                or set(row["ids"]) - set(raw)
            ):
                raise ValueError("invalid pool membership")
            if row["strict"] != (not row["issues"]) or (
                arm == "adaptive" and row["strict"] != (not any(t["errors"] for t in baseline[cid]))
            ):
                raise ValueError("inconsistent strict score")
            h, ndcg, g = metrics(row, grades[cid])
            hits += h
            total += ndcg
            strict += row["strict"]
            graded += g
        summary[arm] = dict(
            strict=strict,
            hit_at_3=hits,
            ndcg_at_3=round(total / len(rows), 4),
            strict_tasks=48 + strict,
            graded_tasks=48 + graded,
        )
    return dict(
        review=labels["review"],
        inputs={p.name: file_hash(p) for p in (CASES, BASE, POOL, LABELS, JUDGE, FEW)},
        summary=summary,
        judge=dict(zero=agreement(grades, judge["predictions"]), few=agreement(grades, few["predictions"])),
        results=results,
    )


def check_live(root, knowledge, device, report):
    pool = json.loads(POOL.read_text())
    with closing(CorpusStore(root, "adaptive", device=device, knowledge_dir=knowledge)) as store:
        if (
            store.index_version != pool["index_version"]
            or file_hash(root / "recipes.faiss") != pool["vectors_sha256"]
        ):
            raise ValueError("live index mismatch")
        actual = evaluate(load_cases(CASES), mode="corpus", store=store)["cases"]
        expected = report["results"]["knowledge"]["rows"]
        failures = {c["id"] for c in actual if not c["passed"]}
        choices = {
            c["id"]: c["turns"][0]["state"]["pending_search"]["ids"] for c in actual if c["id"] in expected
        }
        if (
            len(actual) != 60
            or failures != {cid for cid, r in expected.items() if not r["strict"]}
            or choices != {cid: r["ids"] for cid, r in expected.items()}
        ):
            raise ValueError("live run disagrees with frozen results")
        print("live parity", store.calls)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/xcf"))
    parser.add_argument("--knowledge", type=Path, default=Path("outputs/knowledge"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", default="auto")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--review-dir", type=Path)
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--inspect", action="store_true")
    modes.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.review_dir:
        review_forms(args.root, args.review_dir)
        return
    if args.verify:
        archived = json.loads(LEGACY.read_text())
        if summarize(archived["results"], historical=True) != archived:
            raise ValueError("historical report mismatch")
    if args.verify or args.live:
        prior = json.loads(args.report.read_text())
        report = summarize(prior["results"])
        if prior != report:
            raise ValueError("report mismatch")
        if args.live:
            check_live(args.root, args.knowledge, args.device, report)
    else:
        results = replay(args.root, args.knowledge)
        if args.inspect:
            inspect(results, args.root)
            return
        report = summarize(results)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(report["summary"], report["judge"])


if __name__ == "__main__":
    main()
