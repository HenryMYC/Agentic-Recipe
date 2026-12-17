"""Local-only blind review bundles. Preparing a bundle never invokes the agent."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from agentic_recipe.RAG.corpus import file_hash
from agentic_recipe.RAG.retrieval import CorpusStore
from agentic_recipe.evals.cases import load_cases
from agentic_recipe.ingredients import normalized
from agentic_recipe.knowledge.catalog import title_key
from scripts.audit_corpus_cases import audit, DEV, PRIVATE, targets
from scripts.eval_knowledge import CASES, LABELS, agreement

BASE = Path("docs/reports/phase3.6-candidates.json")
DATA = Path("evals/datasets")
OUT = Path("outputs/phase38/review-bundle")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def digest(obj):
    return sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def clean(text):
    return "".join(c for c in normalized(text) if c.isalnum())


def bigrams(text):
    return set(zip(text, text[1:]))


def near(a, b):
    if a == b:
        return True
    if min(len(a), len(b)) < 5:
        return False
    x, y = bigrams(a), bigrams(b)
    return 2 * len(x & y) >= 0.8 * (len(x) + len(y))


def training_queries(path):
    if not path:
        return []
    rows = [json.loads(line)["user"] for line in path.read_text(encoding="utf8").splitlines()]
    if not rows or not all(isinstance(x, str) and clean(x) for x in rows):
        raise ValueError("empty training query inventory")
    return rows


def leakage(cases, store, training):
    public = [
        DEV,
        *sorted((DATA / "dev").rglob("*.jsonl")),
        *sorted((DATA / "regression").rglob("*.jsonl")),
    ]
    development = [c for p in public for c in load_cases(p)["cases"]]
    experiments = DATA / "experiments"
    queries = [t["user"] for c in development for t in c["turns"]]
    retrieval = read(experiments / "retrieval.json")
    queries.extend(r["query"] for r in retrieval)
    queries.extend(r["text"] for r in read(experiments / "skills.json"))
    blocked = {title_key(t) for r in retrieval for t in r.get("titles", [])}
    blocked.update(
        title_key(r.dish)
        for r in store.fetch_recipes(list(set(targets(load_cases(DEV)["cases"])))).values()
    )
    # A full script and a single prompt have different implications. Keep follow-up
    # boilerplate out of fuzzy matching, but flag exact training overlaps at any turn.
    first = [clean(c["turns"][0]["user"]) for c in cases]
    dev = {clean(q) for q in queries}
    train = {clean(q) for q in training}
    compared = defaultdict(set)
    for src, strings in [("dev", dev), ("training", train)]:
        for text in strings:
            for gram in bigrams(text):
                compared[gram].add((src, text))
    views = {clean(row[0]) for row in store.conn.execute("SELECT query FROM query_views")}
    flags = defaultdict(set)
    neighbors = defaultdict(set)
    prior = {}
    fingerprints = {}
    for i, c in enumerate(cases):
        cid = c["id"]
        q = first[i]
        for t in c["turns"]:
            key = clean(t["user"])
            if key in train:
                flags[cid].add("exact_training")
            if key in views:
                flags[cid].add("exact_view")
        if q in dev:
            flags[cid].add("exact_dev")
        for src, text in set().union(*(compared[g] for g in bigrams(q))):
            if text != q and near(q, text):
                flags[cid].add("near_" + src)
        for j in range(i):
            if near(q, first[j]):
                tag = "same_template" if c["group_id"] == cases[j]["group_id"] else "cross_group"
                neighbors[cid].add(cases[j]["id"])
                neighbors[cases[j]["id"]].add(cid)
                flags[cid].add(tag)
                flags[cases[j]["id"]].add(tag)
        for rid, r in store.fetch_recipes(list(set(targets([c])))).items():
            title = title_key(r.dish)
            if title in blocked:
                flags[cid].add("public_entity")
            for table, key, tag in (
                (prior, title, "shared_entity"),
                (fingerprints, digest([r.ingredients, r.steps]), "duplicate_recipe"),
            ):
                other = table.setdefault(key, cid)
                if other != cid:
                    flags[cid].add(tag)
                    flags[other].add(tag)
    return {k: sorted(v) for k, v in flags.items() if v}, neighbors


def inputs(store, path, training):
    audit_data = audit(path, store)
    if path.resolve() == PRIVATE.resolve() and audit_data != read(BASE):
        raise ValueError("original candidate cohort changed")
    labels = read(LABELS)
    if labels["index_version"] != store.index_version:
        raise ValueError("relevance corpus mismatch")
    private = load_cases(path)["cases"]
    flags, neighbors = leakage(private, store, training_queries(training))
    items = {}
    for c in private:
        refs = store.references(list(set(targets([c]))))
        items["task/" + c["id"]] = dict(
            kind="task",
            case=c,
            refs={str(k): v for k, v in refs.items()},
            flags=flags.get(c["id"], []),
            similar_tasks=sorted(neighbors[c["id"]]),
        )
    questions = {c["case_id"]: c["turns"][0]["user"] for c in read(CASES)}
    for cid, values in labels["grades"].items():
        for rid in values:
            items[f"pair/{cid}/{rid}"] = dict(
                kind="pair", question=questions[cid], ref=store.references([int(rid)])[int(rid)]
            )
    meta = dict(
        protocol=1,
        cases=file_hash(path),
        labels=file_hash(LABELS),
        index=store.index_version,
        policy=store.knowledge_version,
        training=file_hash(training) if training else None,
        flags=dict(Counter(f for tags in flags.values() for f in tags)),
        flagged_tasks=len(flags),
        counts=dict(Counter(v["kind"] for v in items.values())),
        items_sha256=digest(items),
    )
    return meta, items


def prepare(out, meta, items):
    out.mkdir(parents=True, exist_ok=False)
    write(out / "manifest.json", meta)
    for seed in (1, 2):
        keys = sorted(items)
        Random(seed).shuffle(keys)
        rows = [dict(key=k, evidence=items[k], decision=None, reason="") for k in keys]
        form_path = out / f"review-{seed}.json"
        write(form_path, dict(bundle=digest(meta), reviewer="", date="", rows=rows))
        check = {r["key"]: r["evidence"] for r in read(form_path)["rows"]}
        if digest(check) != meta["items_sha256"]:
            raise ValueError("review evidence failed JSON round trip")


def person(form):
    name = form["reviewer"]
    if not isinstance(name, str) or not name.strip() or date.fromisoformat(form["date"]) > date.today():
        raise ValueError("reviewer and valid review date required")
    return name.strip().casefold()


def validate(form, meta, items):
    person(form)
    if form["bundle"] != digest(meta):
        raise ValueError("wrong review bundle")
    values = {}
    for row in form["rows"]:
        k = row["key"]
        if k in values or k not in items or digest(row["evidence"]) != digest(items[k]):
            raise ValueError("duplicate, unknown or edited evidence")
        v = row["decision"]
        if items[k]["kind"] == "task":
            if v not in ("accept", "revise", "exclude"):
                raise ValueError("invalid task decision")
        elif type(v) is not int or not 0 <= v <= 3:
            raise ValueError("invalid relevance grade")
        if not isinstance(row["reason"], str) or not row["reason"].strip():
            raise ValueError("missing rationale")
        values[k] = v
    if values.keys() != items.keys():
        raise ValueError("missing assessments")
    return values


def reconcile(forms, meta, items):
    a, b = [validate(f, meta, items) for f in forms]
    if person(forms[0]) == person(forms[1]):
        raise ValueError("two distinct reviewers required")
    disputed = {k for k in a if a[k] != b[k] or items[k].get("flags")}

    def scores(values):
        result = defaultdict(dict)
        for k, v in values.items():
            if k.startswith("pair/"):
                _, cid, rid = k.split("/")
                result[cid][rid] = v
        return result

    summary = agreement(scores(a), scores(b))
    summary["task_disagreements"] = sum(k.startswith("task/") and a[k] != b[k] for k in a)
    return a, summary, disputed


def decide_release(meta, items, forms, arbitration):
    decisions, summary, disputed = reconcile(forms, meta, items)
    if not meta.get("training"):
        raise ValueError("training inventory not checked")
    if any(
        set(x.get("flags", []))
        & {"exact_training", "duplicate_recipe", "shared_entity", "public_entity", "exact_dev"}
        for x in items.values()
    ):
        raise ValueError("remove direct overlaps and repeat review")
    if disputed:
        if not arbitration or person(arbitration) in {person(f) for f in forms}:
            raise ValueError("separate adjudication required")
        if arbitration.get("reviews") != digest(forms):
            raise ValueError("stale adjudication")
        decisions.update(validate(arbitration, meta, {k: items[k] for k in disputed}))
    if any(v != "accept" for k, v in decisions.items() if k.startswith("task/")):
        raise ValueError("replace rejected tasks and repeat review")
    return decisions, summary


def freeze(out, meta, items, forms, arbitration, path):
    decisions, summary = decide_release(meta, items, forms, arbitration)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != meta["cases"] or digest(items) != meta["items_sha256"]:
        raise ValueError("input changed during review")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)
        (dest / "cases.json").write_bytes(raw)
        write(dest / "decisions.json", decisions)
        write(
            dest / "release.json",
            dict(
                status="reviewed",
                bundle=meta,
                agreement=summary,
                reviewers=[dict(name=f["reviewer"], date=f["date"]) for f in forms],
                reviews=digest(forms),
                arbitration=digest(arbitration),
                decisions=digest(decisions),
                date=str(date.today()),
            ),
        )
        dest.rename(out)


def verify_release(out, meta, items, forms, arbitration):
    decisions, summary = decide_release(meta, items, forms, arbitration)
    record = read(out / "release.json")
    if (
        record["status"] != "reviewed"
        or record["bundle"] != meta
        or record["reviews"] != digest(forms)
        or record["arbitration"] != digest(arbitration)
        or record["decisions"] != digest(decisions)
        or digest(read(out / "decisions.json")) != digest(decisions)
        or file_hash(out / "cases.json") != meta["cases"]
        or record["agreement"] != summary
        or record["reviewers"] != [dict(name=f["reviewer"], date=f["date"]) for f in forms]
    ):
        raise ValueError("release does not match reviewed inputs")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prepare", "check", "freeze", "verify"])
    p.add_argument("--root", type=Path, default=Path("outputs/xcf"))
    p.add_argument("--knowledge", type=Path, default=Path("outputs/knowledge"))
    p.add_argument("--cases", type=Path, default=PRIVATE)
    p.add_argument("--training", type=Path)
    p.add_argument("--bundle", type=Path, default=OUT)
    p.add_argument("--release", type=Path)
    args = p.parse_args()
    with closing(CorpusStore(args.root, knowledge_dir=args.knowledge)) as store:
        meta, items = inputs(store, args.cases, args.training)
    out = args.bundle
    if args.mode == "prepare":
        prepare(out, meta, items)
        print(json.dumps(meta, indent=2))
        return
    if read(out / "manifest.json") != meta:
        raise ValueError("review inputs changed")
    forms = [read(out / f"review-{n}.json") for n in (1, 2)]
    _, summary, disputed = reconcile(forms, meta, items)
    print(summary, "to adjudicate", len(disputed))
    arbitration = out / "arbitration.json"
    if args.mode == "check":
        if disputed and not arbitration.exists():
            write(
                arbitration,
                dict(
                    bundle=digest(meta),
                    reviews=digest(forms),
                    reviewer="",
                    date="",
                    rows=[
                        dict(key=k, evidence=items[k], decision=None, reason="") for k in sorted(disputed)
                    ],
                ),
            )
        return
    if not args.release:
        p.error("--release must name a new directory")
    decision = read(arbitration) if disputed else None
    if args.mode == "freeze":
        freeze(args.release, meta, items, forms, decision, args.cases)
    verify_release(args.release, meta, items, forms, decision)


if __name__ == "__main__":
    main()
