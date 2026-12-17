"""Preserve variants through retrieval and constraint checks before dish deduplication."""

from __future__ import annotations
from typing import Any, Dict, List, Sequence, Set

from agentic_recipe.ingredients import normalized as normalized_title
from agentic_recipe.knowledge.constraints import decide
from ....rag_store import retrieve_recipes
from ....state import DialogueState
from ....tools import ToolRuntime


def _merge_candidates_by_recipe_id(groups: Sequence[List[Dict[str, Any]]], k: int) -> List[Dict[str, Any]]:
    """
    Merge multiple retrieve_recipes outputs.
    Keep the best score per recipe_id, preserve descending score order.
    """
    best: Dict[int, Dict[str, Any]] = {}
    for cands in groups:
        for c in cands:
            try:
                rid = int(c.get("recipe_id"))
            except Exception:
                continue
            prev = best.get(rid)
            if prev is None or float(c.get("score", 0.0)) > float(prev.get("score", 0.0)):
                best[rid] = c

    out = sorted(best.values(), key=lambda x: float(x.get("score", 0.0)), reverse=True)
    return out[: int(k)]


def retrieve_multi(
    store: ToolRuntime,
    *,
    queries: Sequence[str],
    views: Sequence[str],
    k: int,
    exclude_recipe_ids: Set[int],
) -> List[Dict[str, Any]]:
    groups: List[List[Dict[str, Any]]] = []
    for q in queries:
        qq = (q or "").strip()
        if not qq:
            continue
        groups.append(
            retrieve_recipes(
                store, query=qq, views=views, k=k, exclude_recipe_ids=exclude_recipe_ids, dedupe_dish=False
            )
        )
    if not groups:
        return []
    return _merge_candidates_by_recipe_id(groups, k=int(k))


def eligible_candidates(store, cands: List[dict], state: DialogueState):
    # Two versions of one dish may disagree about an excluded ingredient.
    kept, removed = [], []
    for row in cands:
        result = decide(row, state.taboos, state.exceptions)
        if result.status == "ALLOW":
            kept.append(row)
            continue
        rid = row["recipe_id"]
        removed.append((rid, list(result.path[:1])))
        store.filtered.append(dict(id=rid, reason="unknown" if result.status == "UNKNOWN" else "taboo"))
        store.constraint_events.append(
            dict(id=rid, status=result.status, field=result.field, rule=result.reason)
        )
    if store.memory:
        kept = store.memory.rank(kept)
    by_dish = {}
    for candidate in kept:
        key = candidate.get("dish_id") or candidate["dish"]
        if key in by_dish:
            store.filtered.append({"id": candidate["recipe_id"], "reason": "same_dish"})
        by_dish.setdefault(key, candidate)
    return list(by_dish.values()), removed


def find(tools, state, query, *, kind="dish", k=12, exclude=None, expand=True, source_only=False):
    queries = [query]
    views = ["how_to", "keyword"]
    if kind == "pantry":
        views = ["ingredient"]
        if expand and tools.expand_queries:
            queries = [f"{query} 做什么菜", f"只有{query}能做什么", query]
    elif kind == "health":
        views = ["health", "keyword", "how_to"]
        queries = [f"少油少盐 {query} 怎么做", f"减脂 {query} 怎么做", f"{query} 低脂 高蛋白"]
    elif expand and tools.expand_queries:
        queries = [f"{query}怎么做", f"{query} 的做法", f"{query} 家常做法", f"{query} 详细做法", query]
    rows = retrieve_multi(tools, queries=queries, views=views, k=k, exclude_recipe_ids=exclude or set())
    if not rows and not tools.suggestions and not exclude and kind == "dish":
        normalized = query.replace("大蒜", "蒜").replace("马铃薯", "土豆").replace("西红柿", "番茄")
        if normalized != query:
            rows = retrieve_multi(
                tools, queries=[normalized], views=views, k=k, exclude_recipe_ids=exclude or set()
            )
    if source_only:
        # Only the adaptation path gets to inspect an excluded original, never serve it.
        if tools.skills.stack[:-1] != ["recipe-adaptation"]:
            from ....tools import ToolError

            raise ToolError("skill_dependency")
        return rows, []
    return eligible_candidates(tools, rows, state)


def alternatives(tools, state):
    """Filter original variants before asking the user to select one."""
    rows, _ = eligible_candidates(tools, tools.suggestions, state)
    unique = {}
    for row in rows:
        unique.setdefault(normalized_title(row["dish"]), row)
    return list(unique.values())[:3]
