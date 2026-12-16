"""Inventory-first compatibility policy and bounded, comparable menu solvers."""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from itertools import combinations
from dataclasses import dataclass
from ....food_filter import canonical_food, pantry_food

_PANTRY_SYNONYMS: Dict[str, List[str]] = {
    "牛排": ["牛排", "牛小排"],
    "牛肉": ["牛肉", "肥牛", "牛腩", "牛里脊", "牛筋", "牛腱"],
    "鸡翅": ["鸡翅", "翅中", "翅根", "鸡翼"],
    "鸡腿": ["鸡腿", "鸡腿肉"],
    "鸡胸": ["鸡胸", "鸡胸肉"],
    "土豆": ["土豆", "马铃薯"],
    "番茄": ["番茄", "西红柿"],
    "豆腐": ["豆腐"],
    "鸡蛋": ["鸡蛋", "蛋液"],
}


def _match_score_for_item(dish_text: str, ing_text: str, item: str) -> int:
    item = canonical_food(item)
    keys = _PANTRY_SYNONYMS.get(item, [item])
    # Titles can boost a match, but are not evidence that the ingredient is used.
    return max((4 if kw in dish_text else 1 for kw in keys if kw in ing_text), default=0)


def _candidate_primary_anchor(c: Dict[str, Any], pantry: Sequence[str]) -> Tuple[Optional[str], int]:
    """
    Return (best_pantry_item, hit_score).
    """
    ing_text = " ".join(pantry_food(x) for x in c.get("ingredients") or [])
    dish = (c.get("dish") or "") + " " + (c.get("name") or "")
    best_item = None
    best_score = 0
    for item in pantry:
        sc = _match_score_for_item(dish, ing_text, item)
        if sc > best_score:
            best_item, best_score = item, sc
    return best_item, best_score


def pick_diverse_menu(
    cands: List[Dict[str, Any]],
    pantry: Sequence[str],
    *,
    n: int,
) -> List[Tuple[Dict[str, Any], str]]:
    """
    Pick n dishes:
    - prefer matching each pantry item (diversity)
    - avoid picking multiple dishes anchored to the same pantry item when possible
    Returns list of (candidate, reason_anchor_item).
    """
    pantry = [x for x in pantry if isinstance(x, str) and x.strip()]
    if n <= 0:
        return []

    # Precompute anchors
    scored: List[Tuple[Dict[str, Any], str, int, float]] = []
    for c in cands:
        anchor, hit = _candidate_primary_anchor(c, pantry)
        if anchor:
            scored.append((c, anchor, hit, float(c.get("score", 0.0))))

    # Step 1: try one dish per pantry item
    selected: List[Tuple[Dict[str, Any], str]] = []
    used_recipe: Set[int] = set()
    for item in pantry:
        # candidates that best match this item
        pool = [x for x in scored if x[1] == item and x[2] > 0]
        pool.sort(key=lambda x: (x[0].get("personal", (0, 0)), x[2], x[3]), reverse=True)
        for c, anchor, hit, sc in pool:
            rid = int(c.get("recipe_id", -1))
            if rid in used_recipe:
                continue
            selected.append((c, item))
            used_recipe.add(rid)
            break
        if len(selected) >= n:
            return selected

    # Step 2: fill remaining by high score, but prefer new anchors
    used_anchors = {a for _, a in selected}
    rest = [x for x in scored if int(x[0].get("recipe_id", -1)) not in used_recipe]
    # prefer: anchor not used, higher hit, higher score
    rest.sort(
        key=lambda x: ((x[1] not in used_anchors), x[0].get("personal", (0, 0)), x[2], x[3]), reverse=True
    )
    for c, anchor, hit, sc in rest:
        rid = int(c.get("recipe_id", -1))
        if rid in used_recipe:
            continue
        selected.append((c, anchor))
        used_recipe.add(rid)
        if len(selected) >= n:
            break

    return selected


@dataclass(frozen=True)
class Features:
    covered: frozenset
    missing: frozenset
    primary: str
    preference: int


def features(row, pantry):
    foods = [pantry_food(x) for x in row["ingredients"]]
    used = frozenset(p for p in pantry if any(_match_score_for_item("", x, p) for x in foods))
    missing = frozenset(x for x in foods if not any(_match_score_for_item("", x, p) for p in pantry))
    taste, feedback = row.get("personal", (0, 0))
    return Features(used, missing, foods[0], 2 * taste + feedback)


def measure(items):
    covered = len(set().union(*(f.covered for f in items)))
    missing = len(set().union(*(f.missing for f in items)))
    diverse = len({f.primary for f in items})
    preference = sum(f.preference for f in items)
    score = 5 * covered + 2 * diverse + preference - 2 * missing
    return dict(score=score, covered=covered, missing=missing, diverse=diverse, preference=preference)


def solve(rows, pantry, n, method, *, locked=(), width=3, economy=False):
    """All methods see the same first 20 eligible titles; locks participate in utility."""
    if method not in {"greedy", "beam", "exact"} or width < 1 or not 1 <= n <= 4 - len(locked):
        raise ValueError("invalid planner configuration")
    pantry = list(dict.fromkeys(canonical_food(x) for x in pantry))
    titles = {r.get("dish") or r["name"] for r in locked}
    seen = {r["recipe_id"] for r in locked}
    pool = []
    for row in rows:
        if row["dish"] in titles or row["recipe_id"] in seen:
            continue
        if not _candidate_primary_anchor(row, pantry)[0]:
            continue
        pool.append(row)
        titles.add(row["dish"])
        seen.add(row["recipe_id"])
        if len(pool) == 20:
            break
    info = dict(method=method, candidates=len(pool), evaluated=0, economy=economy)
    if len(pool) < n:
        return [], info
    fixed = [features(r, pantry) for r in locked]
    values = [features(r, pantry) for r in pool]

    def metrics(ids):
        return measure(fixed + [values[i] for i in ids])

    def key(ids):
        info["evaluated"] += 1
        m = metrics(ids)
        return (m["missing"] if economy else 0, -m["score"], ids)

    indices = range(len(pool))
    if method == "exact":
        best = min(combinations(indices, n), key=key)
    else:
        beam = [()]
        for _ in range(n):
            options = {tuple(sorted((*ids, i))) for ids in beam for i in indices if i not in ids}
            beam = sorted(options, key=key)[: 1 if method == "greedy" else width]
        best = beam[0]
    info.update(metrics(best))
    return [(pool[i], _candidate_primary_anchor(pool[i], pantry)[0]) for i in best], info


def plan(skills, rows, pantry, n, request, locked=()):
    economy = any(x in request for x in ("少买", "少采购", "少补", "省采购"))
    method = skills.planner
    if method == "auto" and not economy:
        skills.plan = {"method": "inventory"}
        return pick_diverse_menu(rows, pantry, n=n)
    if not n:
        return []
    picked, skills.plan = solve(
        rows, pantry, n, "exact" if method == "auto" else method, locked=locked, economy=economy
    )
    return picked
