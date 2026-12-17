"""Version-bound holdout review, ingredient coverage and evidence-aware reordering."""

from datetime import date
from copy import deepcopy
from types import SimpleNamespace

import pytest

from agentic_recipe.knowledge.constraints import decide
from agentic_recipe.knowledge.catalog import fish_shape, prefer_species, affected_steps
from scripts import review_release as review


@pytest.mark.parametrize(
    "key,text,expected",
    [
        ("坚果", "核桃仁", "REJECT"),
        ("小麦", "低粉", "REJECT"),
        ("大豆", "腐竹", "REJECT"),
        ("酒", "黄酒", "REJECT"),
        ("鸡肉", "凤爪", "REJECT"),
        ("乳制品", "黑巧克力", "UNKNOWN"),
        ("鸡蛋", "沙拉酱", "UNKNOWN"),
        ("海鲜", "高汤", "UNKNOWN"),
        ("小麦", "饺子皮", "UNKNOWN"),
        ("坚果", "花生", "ALLOW"),
        ("小麦", "玉米淀粉", "ALLOW"),
        ("鸡肉", "鸡蛋清", "ALLOW"),
        ("鸡肉", "鸡", "REJECT"),
        ("鸭", "鸭蛋", "ALLOW"),
        ("香菜", "芫荽", "REJECT"),
        ("小麦", "全麦粉", "REJECT"),
        ("海鲜", "鲫鱼", "REJECT"),
        ("肉类", "吉利丁片", "UNKNOWN"),
    ],
)
def test_additional_food_cases(key, text, expected):
    assert decide({"ingredients": [text]}, [key]).status == expected


def test_single_fish_preference_is_evidence_bound():
    head = [(0, (30, 1)), (1, (44, 0.9)), (2, (72, 0.6))]
    features = {
        30: (1, {"草鱼", "鱼", "fish:whole"}),
        44: (2, {"鲈鱼", "鱼", "fish:cut"}),
        72: (3, {"鱼", "鲈鱼", "fish:whole"}),
    }
    assert prefer_species("整条鲈鱼", head, features) == [head[2], *head[:2]]
    assert prefer_species("鲈鱼怎么做", head, features) == [head[1], head[0], head[2]]
    for query in ("带鱼", "整条鱼", "鲈鱼或草鱼", "不要鲈鱼和草鱼", "不含鲈鱼"):
        assert prefer_species(query, head, features) == head
    assert fish_shape(["一条草鱼"], ["鱼切成段"]) == "fish:cut"
    assert fish_shape(["鲈鱼"], ["去鳞"]) == "fish:whole"
    assert fish_shape(["鲈鱼"], ["上锅蒸"]) == "fish:unknown"


@pytest.mark.parametrize(
    "last",
    [
        "撒上香菜，再炒两分钟",
        "不撒香菜",
        "撒香菜和葱花",
        "撒上香菜（可选）",
        "撒香菜末",
        "先加香菜，后撒香菜",
    ],
)
def test_unsafe_or_ambiguous_garnish(last):
    ref = dict(name="豆腐汤", ingredients=["香菜"], steps=["煮开", last])
    assert not affected_steps(ref, "香菜", "葱花")


def test_garnish_requires_single_role():
    ref = dict(name="豆腐汤", ingredients=["香菜"], steps=["煮开", "撒上香菜即可"])
    assert affected_steps(ref, "香菜", "葱花") == [2]
    assert not affected_steps(dict(ref, name="香菜汤"), "香菜", "葱花")
    assert not affected_steps(dict(ref, steps=["撒上香菜", "煮开"]), "香菜", "葱花")
    assert not affected_steps(dict(ref, ingredients=["香菜", "葱花"]), "香菜", "葱花")
    assert not affected_steps(ref, "香菜", "白芝麻")


@pytest.fixture
def bundle(tmp_path):
    path = tmp_path / "original.json"
    path.write_text("[]")
    items = {"task/A": {"kind": "task", "flags": []}, "pair/D/1": {"kind": "pair", "ref": {"name": "abc"}}}
    meta = dict(cases=review.file_hash(path), training="inventory", items_sha256=review.digest(items))
    folder = tmp_path / "bundle"
    review.prepare(folder, meta, items)
    forms = []
    for i in (1, 2):
        form = review.read(folder / f"review-{i}.json")
        form.update(reviewer=f"reviewer-{i}", date=str(date.today()))
        for row in form["rows"]:
            assert row["decision"] is None
            row.update(decision="accept" if row["key"].startswith("task/") else 3, reason="checked")
        forms.append(form)
    return meta, items, forms, path


def test_freeze_preserves_bytes_and_refuses_overwrite(bundle, tmp_path):
    meta, items, forms, path = bundle
    out = tmp_path / "release"
    review.freeze(out, meta, items, forms, None, path)
    assert (out / "cases.json").read_bytes() == path.read_bytes()
    review.verify_release(out, meta, items, forms, None)
    (out / "cases.json").write_text("mutated")
    with pytest.raises(ValueError, match="release"):
        review.verify_release(out, meta, items, forms, None)
    assert review.read(out / "release.json")["decisions"] == review.digest(
        review.read(out / "decisions.json")
    )
    with pytest.raises(FileExistsError):
        review.freeze(out, meta, items, forms, None, path)
    path.write_text("changed")
    with pytest.raises(ValueError):
        review.freeze(tmp_path / "another", meta, items, forms, None, path)


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "missing",
        "tamper",
        "identity",
        "reject",
        "no_inventory",
        "old",
        "blank",
        "bool",
        "leak",
    ],
)
def test_incomplete_review_cannot_publish(bundle, fault):
    meta, items, forms, _ = bundle
    form = forms[1]
    rows = form["rows"]
    task = next(r for r in rows if r["key"] == "task/A")
    pair = next(r for r in rows if r["key"] == "pair/D/1")
    if fault == "duplicate":
        rows.append(rows[0])
    elif fault == "missing":
        rows.pop()
    elif fault == "tamper":
        task["evidence"]["flags"].append("altered")
    elif fault == "identity":
        form["reviewer"] = " REVIEWER-1 "
    elif fault == "reject":
        for f in forms:
            next(r for r in f["rows"] if r["key"] == "task/A")["decision"] = "revise"
    elif fault == "no_inventory":
        meta["training"] = None
        for f in forms:
            f["bundle"] = review.digest(meta)
    elif fault == "old":
        form["bundle"] = "stale"
    elif fault == "blank":
        pair["reason"] = " "
    elif fault == "bool":
        pair["decision"] = True
    elif fault == "leak":
        items["task/A"]["flags"] = ["exact_training"]
        for f in forms:
            next(r for r in f["rows"] if r["key"] == "task/A")["evidence"] = deepcopy(items["task/A"])
    with pytest.raises(ValueError):
        review.decide_release(meta, items, forms, None)


def test_disagreement_needs_separate_adjudication(bundle):
    meta, items, forms, _ = bundle
    pair = next(r for r in forms[1]["rows"] if r["key"] == "pair/D/1")
    pair["decision"] = 1
    _, summary, keys = review.reconcile(forms, meta, items)
    assert keys == {"pair/D/1"} and summary["exact"] == 0
    with pytest.raises(ValueError):
        review.decide_release(meta, items, forms, None)
    arbitration = dict(
        reviewer="third",
        reviews=review.digest(forms),
        date=str(date.today()),
        bundle=review.digest(meta),
        rows=[dict(pair, decision=2)],
    )
    assert review.decide_release(meta, items, forms, arbitration)[0]["pair/D/1"] == 2
    pair["reason"] = "modified"
    with pytest.raises(ValueError):
        review.decide_release(meta, items, forms, arbitration)


def test_near_duplicate_and_training_scan():
    assert review.near("家常番茄炒蛋怎么做", "家常番茄炒蛋怎么做呀")
    assert review.clean("  西红柿炒蛋！") == review.clean("番茄炒蛋")

    class Store:
        def fetch_recipes(self, ids):
            return {}

    store = Store()
    store.conn = SimpleNamespace(execute=lambda q: [])

    def task(key, group):
        return dict(id=key, group_id=group, turns=[dict(user="家常番茄炒蛋怎么做", expected={})])

    flags, neighbors = review.leakage([task("A", "g1"), task("B", "g2")], store, ["家常西红柿炒蛋怎么做"])
    assert "cross_group" in flags["B"] and "exact_training" in flags["A"] and neighbors["B"] == {"A"}
