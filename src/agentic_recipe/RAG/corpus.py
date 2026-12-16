"""Stream the XiaChuFang JSONL into a bounded, locally reproducible retrieval database."""

from __future__ import annotations

import argparse
import heapq
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ..ingredients import ingredient, normalized
from .build_rag_views_v2 import PROMO_BAD_WORDS, clean_text
from .sqlite_schema import create_schema

FORMAT = "xcf-v1"
PROMO = re.compile("|".join(PROMO_BAD_WORDS) + r"|https?://|www\.|加群|二维码|1[3-9]\d{9}", re.I)
WORDS = re.compile(r"[\u4e00-\u9fff]+|[a-z0-9]+")


def terms(s):
    words = []
    for part in WORDS.findall(normalized(s)):
        words.append(part)
        if len(part) > 2 and not part.isascii():
            words.extend(part[i : i + 2] for i in range(len(part) - 1))
    return list(dict.fromkeys(words))


def documents(dish, name, foods):
    ingredients = [ingredient(x) for x in foods]
    return [
        (1, "how_to", f"{dish} {name}", " ".join(terms(f"{dish} {name}"))),
        (2, "ingredient", " ".join(foods), " ".join(terms(" ".join(ingredients)))),
    ]


def valid(row):
    if not isinstance(row, dict):
        return "invalid"
    title = row.get("dish")
    if not isinstance(title, str) or title.strip().lower() in {"", "unknown", "未知"}:
        return "unmapped"
    name = row.get("name")
    if not isinstance(name, str) or not name.strip():
        return "invalid"
    foods, steps = row.get("recipeIngredient"), row.get("recipeInstructions")
    if not all(
        isinstance(v, list) and v and all(isinstance(s, str) and s.strip() for s in v)
        for v in (foods, steps)
    ):
        return "incomplete"
    if (
        len(foods) > 50
        or len(steps) > 60
        or max(map(len, steps)) > 1000
        or len(name) > 100
        or max(map(len, foods)) > 150
    ):
        return "over_limit"
    if PROMO.search(" ".join([name, title, *foods, *steps])):
        return "promotion"
    return None


def select(path, cap):
    digest = sha256()
    counts = Counter()
    groups = {}
    seen = set()
    with path.open("rb") as f:
        for rid, line in enumerate(f, 1):
            digest.update(line)
            counts["lines"] += 1
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                counts["invalid_json"] += 1
                continue
            error = valid(row)
            if error:
                counts[error] += 1
                continue
            dish = row["dish"].strip()
            name = row["name"].strip()
            foods, steps = row["recipeIngredient"], row["recipeInstructions"]
            key = sha256("\0".join([dish, *foods, "\n", *steps]).encode()).digest()
            if key in seen:
                counts["duplicate"] += 1
                continue
            seen.add(key)
            # Favor complete yet compact variants; tie break on stable source line.
            score = (
                4 * (dish in name)
                + min(6, len(steps))
                + min(6, len(foods))
                + min(5, sum(map(len, steps)) // 25)
                - max(0, len(foods) - 15)
            )
            heap = groups.setdefault(dish, [])
            item = (score, -rid, name, foods, steps)
            if len(heap) < cap:
                heapq.heappush(heap, item)
            else:
                heapq.heappushpop(heap, item)
    counts["unique_valid"] = len(seen)
    return groups, dict(counts), digest.hexdigest()


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def build(source, out, cap=2, expected=None):
    if out.exists():
        raise FileExistsError(out)
    if cap < 1:
        raise ValueError("cap must be positive")
    groups, counts, digest = select(source, cap)
    if expected and digest != expected:
        raise ValueError("corpus checksum mismatch")
    if not groups:
        raise ValueError("no usable recipes")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work:
        db = Path(work) / "rag.db"
        signature = sha256(f"{FORMAT}:{digest}:{cap}".encode())
        with closing(sqlite3.connect(db)) as conn:
            create_schema(conn)
            conn.execute("PRAGMA journal_mode=DELETE")
            conn.execute("CREATE VIRTUAL TABLE chinese USING fts5(tokens,view UNINDEXED)")
            conn.execute("CREATE TABLE corpus_meta(document TEXT NOT NULL)")
            for dish in sorted(groups):
                for score, neg, name, foods, steps in sorted(groups[dish], reverse=True):
                    rid = -neg
                    if not all(clean_text(x) for x in foods + steps):
                        counts["empty_after_clean"] = counts.get("empty_after_clean", 0) + 1
                        continue
                    record = (
                        rid,
                        dish,
                        name,
                        json.dumps(foods, ensure_ascii=False),
                        json.dumps(steps, ensure_ascii=False),
                        score,
                    )
                    conn.execute(
                        "INSERT INTO recipes(recipe_id,dish,name,ingredients_json,instructions_json,score) VALUES(?,?,?,?,?,?)",
                        record,
                    )
                    signature.update(json.dumps(record).encode())
                    for suffix, view, raw, tokens in documents(dish, name, foods):
                        qid = rid * 10 + suffix
                        conn.execute(
                            "INSERT INTO query_views VALUES(?,?,?,?,?)", (qid, rid, dish, view, raw)
                        )
                        conn.execute(
                            "INSERT INTO chinese(rowid,tokens,view) VALUES(?,?,?)", (qid, tokens, view)
                        )
                        signature.update(tokens.encode())
            conn.execute("INSERT INTO query_views_fts(query_views_fts) VALUES('rebuild')")
            count, dishes = conn.execute("SELECT count(*),count(DISTINCT dish) FROM recipes").fetchone()
            if not count:
                raise ValueError("empty index")
            manifest = dict(
                format=FORMAT,
                source_sha256=digest,
                counts=counts,
                cap=cap,
                recipes=count,
                dishes=dishes,
                views=count * 2,
                version=signature.hexdigest(),
            )
            conn.execute("INSERT INTO corpus_meta VALUES(?)", (json.dumps(manifest),))
            conn.commit()
            if conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("database integrity check failed")
        (Path(work) / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        Path(work).rename(out)
    return manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("data/recipe_corpus_full.json"))
    p.add_argument("--out", type=Path, default=Path("outputs/xcf"))
    p.add_argument("--cap", type=int, default=2)
    p.add_argument("--verify-mirror", action="store_true")
    args = p.parse_args()
    expected = None
    if args.verify_mirror:
        expected = json.loads(Path("config/corpus-assets.json").read_text())["corpus"]["files"][
            "recipe_corpus_full.json"
        ]["sha256"]
    print(json.dumps(build(args.input, args.out, args.cap, expected), indent=2))


if __name__ == "__main__":
    main()
