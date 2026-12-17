"""Offline sidecar for immutable recipe IDs. Explicit aliases are distinct from proposed variants."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from ..ingredients import ingredient, normalized
from ..RAG.corpus import file_hash
from .constraints import CLOSURE, SYNONYMS, VERSION, mentions

ALIASES = {
    "西红柿炒蛋": "番茄炒蛋",
    "番茄炒鸡蛋": "番茄炒蛋",
    "炒鸡蛋西红柿": "番茄炒蛋",
    "拍青瓜": "拍黄瓜",
    "手拍黄瓜": "拍黄瓜",
    "凉拌拍黄瓜": "拍黄瓜",
    "鸡蛋炒饭": "蛋炒饭",
    "鸡蛋炒米饭": "蛋炒饭",
    "炒饭加鸡蛋": "蛋炒饭",
    "清蒸鲈鱼": "清蒸鲈鱼",
    "麻婆豆腐家常做法": "麻婆豆腐",
    "马铃薯泥": "土豆泥",
    "酸辣洋芋丝": "酸辣土豆丝",
    "白灼鲜虾": "白灼虾",
    "蒜泥西兰花": "蒜蓉西兰花",
    "蒜蓉西蓝花": "蒜蓉西兰花",
    "土豆烧牛肉": "土豆烧牛肉",
    "西红柿牛腩": "番茄牛腩",
    "西红柿炖牛腩": "番茄炖牛腩",
    "葱花煎蛋": "葱花煎鸡蛋",
    "清炒油麦": "清炒油麦菜",
    "可乐焖鸡翅": "可乐鸡翅",
}
LINKS = {normalized(k): normalized(v) for k, v in ALIASES.items()}
PREFIX = re.compile(r"^(家常版?|家庭版|简易版?|快手版?|懒人版|川味|四川|上海|老上海|传统|经典|正宗)")
METHODS = ("炒", "蒸", "拌", "煮", "烤", "炖", "焖", "炸", "煎", "烧", "拍")
# Context-specific substitutions. Apply only to unambiguous cold dressing mentions.
DRESSINGS = (("香醋", "米醋"), ("香醋", "陈醋"), ("白醋", "米醋"), ("米醋", "香醋"))
RULE_VERSION = sha256(
    json.dumps([VERSION, LINKS, PREFIX.pattern, METHODS, DRESSINGS, "catalog-v3"], sort_keys=True).encode()
).hexdigest()


def title_key(title):
    key = normalized(title)
    return LINKS.get(key, key)


def identifier(kind, key):
    return kind + "_" + sha256(key.encode()).hexdigest()[:20]


def food_features(text):
    return {a for _, word, neg in mentions(text) if not neg for a in CLOSURE[word]}


def fingerprint(ref):
    return sha256(
        json.dumps(
            [ref["name"], ref.get("original_title", ""), ref["ingredients"], ref["steps"]],
            ensure_ascii=False,
        ).encode()
    ).hexdigest()


def dressing_steps(ref, old):
    if (
        not re.search("凉拌|拍黄瓜|拍青瓜|拌黄瓜|拌木耳", ref["name"])
        or old in ref["name"]
        or old in ref.get("original_title", "")
    ):
        return []
    items = [s for s in ref["ingredients"] if old in s]
    if (
        len(items) != 1
        or ingredient(items[0]) != old
        or items[0].count(old) != 1
        or re.search(r"[（(]|可选|可不|或|代替", items[0])
    ):
        return []
    changed = [i for i, s in enumerate(ref["steps"], 1) if old in s]
    if len(changed) != 1:
        return []
    step = ref["steps"][changed[0] - 1]
    if (
        step.count(old) != 1
        or not re.search("拌|调|加入|放入|倒入|淋", step)
        or re.search(
            "加热|烧开|腌制|炸|煮|不放|不用|不加|没有|无需|不需要|不要|不含|可不|可省|也可|换成|代替|替换|可用|或者用",
            step,
        )
    ):
        return []
    return changed


SCHEMA = """
CREATE TABLE metadata(document TEXT NOT NULL);
CREATE TABLE ingredient(id TEXT PRIMARY KEY,name TEXT UNIQUE NOT NULL);
CREATE TABLE alias(surface TEXT PRIMARY KEY,entity TEXT NOT NULL);
CREATE TABLE ancestry(child TEXT,parent TEXT,depth INTEGER,PRIMARY KEY(child,parent));
CREATE TABLE dish(id TEXT PRIMARY KEY,name TEXT UNIQUE NOT NULL);
CREATE TABLE title(surface TEXT PRIMARY KEY,dish_id TEXT NOT NULL);
CREATE TABLE variant(child TEXT PRIMARY KEY,parent TEXT NOT NULL,rule TEXT NOT NULL);
CREATE TABLE recipe(rid INTEGER PRIMARY KEY,dish_id TEXT,surface TEXT,features TEXT,source_sha256 TEXT);
CREATE INDEX recipe_dish ON recipe(dish_id);
CREATE TABLE uses_food(rid INTEGER,position INTEGER,entity TEXT,PRIMARY KEY(rid,position,entity));
CREATE INDEX food_lookup ON uses_food(entity,rid);
CREATE TABLE unresolved(term TEXT PRIMARY KEY,frequency INTEGER);
CREATE TABLE substitution(rid INTEGER,old TEXT,new TEXT,role TEXT,steps TEXT,PRIMARY KEY(rid,old,new));
"""


def build(root, out):
    if out.exists():
        raise FileExistsError(out)
    if not (root / "rag.db").is_file():
        raise FileNotFoundError(root)
    with closing(sqlite3.connect((root / "rag.db").resolve().as_uri() + "?mode=ro", uri=True)) as source:
        manifest = json.loads(source.execute("SELECT document FROM corpus_meta").fetchone()[0])
        if manifest != json.loads((root / "manifest.json").read_text()):
            raise ValueError("corpus manifest mismatch")
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            tmp = Path(tmp)
            with closing(sqlite3.connect(tmp / "knowledge.db")) as db:
                db.executescript(SCHEMA)
                counts = populate(db, source)
                if counts["recipes"] != manifest["recipes"]:
                    raise ValueError("recipe count mismatch")
                meta = dict(corpus=manifest["version"], rules=RULE_VERSION, counts=counts)
                db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(meta),))
                db.commit()
                if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    raise ValueError("knowledge integrity check failed")
            meta["sha256"] = file_hash(tmp / "knowledge.db")
            (tmp / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
            tmp.rename(out)
    return meta


def populate(db, source):
    ids = {k: identifier("food", k) for k in sorted(CLOSURE)}
    db.executemany("INSERT INTO ingredient VALUES(?,?)", [(v, k) for k, v in ids.items()])
    db.executemany("INSERT INTO alias VALUES(?,?)", [(k, ids[v]) for k, v in sorted(SYNONYMS.items())])
    db.executemany(
        "INSERT INTO ancestry VALUES(?,?,?)",
        [(ids[k], ids[a], i) for k in ids for i, a in enumerate(CLOSURE[k])],
    )
    counts = Counter()
    unknown = Counter()
    titles = {}
    for rid, dish, title, foods, steps in source.execute(
        "SELECT recipe_id,dish,name,ingredients_json,instructions_json FROM recipes ORDER BY recipe_id"
    ):
        foods, steps = json.loads(foods), json.loads(steps)
        key = title_key(dish)
        titles[dish] = key
        ref = dict(name=dish, original_title=title, ingredients=foods, steps=steps)
        features = set()
        for pos, item in enumerate(foods, 1):
            counts["ingredient_rows"] += 1
            name = ingredient(item)
            words = {word for _, word, negative in mentions(name) if not negative}
            if not words:
                unknown[name] += 1
            else:
                counts["mention_rows"] += 1
            if name in SYNONYMS or name in ids:
                counts["exact_rows"] += 1
            for word in sorted(words):
                features.update(CLOSURE[word])
                db.execute("INSERT INTO uses_food VALUES(?,?,?)", (rid, pos, ids[word]))
        text = dish + " " + " ".join(steps)
        features.update("method:" + m for m in METHODS if m in text)
        db.execute(
            "INSERT INTO recipe VALUES(?,?,?,?,?)",
            (
                rid,
                identifier("dish", key),
                normalized(dish),
                json.dumps(sorted(features)),
                fingerprint(ref),
            ),
        )
        for old, new in DRESSINGS:
            changed = dressing_steps(ref, old)
            if changed:
                db.execute(
                    "INSERT INTO substitution VALUES(?,?,?,?,?)",
                    (rid, old, new, "cold_dressing", json.dumps(changed)),
                )
                counts["substitutions"] += 1
        counts["recipes"] += 1
    names = set(titles.values())
    for key in sorted(names):
        did = identifier("dish", key)
        db.execute("INSERT INTO dish VALUES(?,?)", (did, key))
        base = PREFIX.sub("", key)
        if base != key and base in names:
            db.execute(
                "INSERT INTO variant VALUES(?,?,?)", (did, identifier("dish", base), "prefix_candidate")
            )
            counts["variant_candidates"] += 1
    db.executemany(
        "INSERT INTO title VALUES(?,?)", [(k, identifier("dish", v)) for k, v in sorted(titles.items())]
    )
    db.executemany("INSERT INTO unresolved VALUES(?,?)", unknown.most_common())
    return dict(
        counts,
        food_entities=len(ids),
        titles=len(titles),
        dish_entities=len(names),
        unknown_terms=len(unknown),
    )


class Catalog:
    def __init__(self, root, corpus):
        root = Path(root)
        meta = json.loads((root / "manifest.json").read_text())
        db = root / "knowledge.db"
        if meta.pop("sha256") != file_hash(db) or meta["rules"] != RULE_VERSION or meta["corpus"] != corpus:
            raise ValueError("knowledge checksum, policy or corpus mismatch")
        self.db = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        try:
            if json.loads(self.db.execute("SELECT document FROM metadata").fetchone()[0]) != meta:
                raise ValueError("knowledge metadata mismatch")
            self.names = frozenset(r[0] for r in self.db.execute("SELECT name FROM dish"))
        except Exception:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def recognizes(self, title):
        return title_key(title) in self.names

    def lookup(self, title):
        return [
            r[0]
            for r in self.db.execute(
                "SELECT rid FROM recipe WHERE dish_id=? ORDER BY surface=? DESC,rid",
                (identifier("dish", title_key(title)), normalized(title)),
            )
        ]

    def enrich(self, query, hits, semantic):
        if not hits:
            return hits, {}
        placeholders = ",".join("?" for _ in hits)
        records = {
            rid: (did, set(json.loads(features)))
            for rid, did, features in self.db.execute(
                f"SELECT rid,dish_id,features FROM recipe WHERE rid IN ({placeholders})",
                [rid for rid, _ in hits],
            )
        }
        if len(records) != len(hits):
            raise ValueError("missing or duplicate recipe in catalog")
        if semantic:
            foods = food_features(query)
            methods = {"method:" + m for m in METHODS if m in query}

            def score(pair):
                pos, (rid, _) = pair
                features = records[rid][1]
                return (
                    len(foods & features) / max(1, len(foods))
                    + 0.35 * len(methods & features) / max(1, len(methods))
                    + 0.5 / (pos + 1)
                )

            head = [(0, hits[0]), *sorted(enumerate(hits[1:20], 1), key=score, reverse=True)]
            hits = [(rid, 1 / i) for i, (_, (rid, _)) in enumerate(head, 1)] + hits[len(head) :]
        return hits, {rid: pair[0] for rid, pair in records.items()}

    def substitutions(self, sources, old, new):
        return {rid: p for rid, ref in sources.items() if (p := self.patch(rid, ref, old, new))}

    def patch(self, rid, source, old, new):
        row = self.db.execute(
            """SELECT r.source_sha256,s.steps FROM recipe r JOIN substitution s ON r.rid=s.rid
            WHERE r.rid=? AND s.old=? AND s.new=? AND s.role='cold_dressing'""",
            (rid, old, new),
        ).fetchone()
        if not row or row[0] != fingerprint(source) or (old, new) not in DRESSINGS:
            return None
        changed = json.loads(row[1])
        if not changed or changed != dressing_steps(source, old):
            return None
        return dict(
            source_id=rid,
            name=source["name"],
            removed=old,
            added=new,
            ingredients=[s.replace(old, new) for s in source["ingredients"]],
            steps=[s.replace(old, new) for s in source["steps"]],
            changed_steps=changed,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/xcf"))
    p.add_argument("--out", type=Path, default=Path("outputs/knowledge"))
    args = p.parse_args()
    print(json.dumps(build(args.root, args.out), indent=2))


if __name__ == "__main__":
    main()
