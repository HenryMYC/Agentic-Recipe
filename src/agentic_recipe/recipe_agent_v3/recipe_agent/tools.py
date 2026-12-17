"""Turn-scoped tool budgets and evidence checks. Only the worker reads the index."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from threading import BoundedSemaphore
from time import perf_counter

from ...knowledge.constraints import VERSION
from .food_filter import candidate_violates_taboos, pantry_food
from .rag_store import RecipeSource

# One read at a time, even after the caller has stopped waiting. Bound queued work too.
_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recipe-read")
_SLOTS = BoundedSemaphore(8)
_VIEWS = {"ingredient", "how_to", "keyword", "health"}


class ToolError(Exception):
    """Codes are safe to put in a trace. Backend messages may contain user input."""


@dataclass(frozen=True)
class Budget:
    max_calls: int = 8
    timeout: float = 5.0
    retries: int = 1

    def __post_init__(self):
        if self.max_calls < 1 or self.timeout <= 0 or self.retries not in (0, 1):
            raise ValueError("无效的工具执行预算")


def _read(function, timeout, **kwargs):
    if not _SLOTS.acquire(blocking=False):
        raise ToolError("busy")
    try:
        future = _WORKER.submit(function, **kwargs)
    except Exception:
        _SLOTS.release()
        raise
    future.add_done_callback(lambda _: _SLOTS.release())
    try:
        return future.result(timeout=timeout)
    except FutureTimeout as exc:
        future.cancel()
        raise TimeoutError from exc


def _valid_id(rid):
    return type(rid) is int and 0 < rid < 2**63


def _valid_recipe(item, name_key):
    return (
        isinstance(item, dict)
        and isinstance(item.get(name_key), str)
        and item[name_key].strip()
        and all(
            isinstance(item.get(k), list)
            and item[k]
            and all(isinstance(s, str) and s.strip() for s in item[k])
            for k in ("ingredients", "steps")
        )
    )


def validate_menu(raw, state, refs, eligible_ids, index_version, citations=()):
    """Check the entire source for restrictions even if the rendered steps are truncated."""
    if not isinstance(raw, str) or not raw.strip():
        raise ToolError("empty_response")
    if not raw.lstrip().startswith(("{", "[")):
        if "{" in raw or "}" in raw:
            raise ToolError("invalid_text")
        for citation in citations:
            rid = citation["recipe_id"]
            ref = refs.get(rid)
            if (
                not ref
                or rid not in eligible_ids
                or rid not in state.last_recipe_ids
                or citation["index_version"] != index_version
                or candidate_violates_taboos(ref, state.taboos, state.exceptions)[0]
            ):
                raise ToolError("invalid_citation")
            for step in citation["step_ids"]:
                if not 1 <= step <= len(ref["steps"]) or f"第{step}步 {ref['steps'][step - 1]}" not in raw:
                    raise ToolError("invalid_citation")
        return [], list(citations)
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise ToolError("invalid_json") from exc
    dishes = payload.get("dishes") if isinstance(payload, dict) else None
    if not isinstance(dishes, list) or not dishes or len(dishes) > 4:
        raise ToolError("invalid_menu")
    menu, evidence = [], []
    seen_ids, seen_names = set(), set()
    for position, dish in enumerate(dishes, 1):
        if not _valid_recipe(dish, "name") or not _valid_id(dish.get("recipe_id")):
            raise ToolError("invalid_dish")
        if not isinstance(dish.get("reason"), str) or not dish["reason"].strip():
            raise ToolError("invalid_reason")
        rid = dish["recipe_id"]
        ref = refs.get(rid)
        if rid not in eligible_ids or not ref:
            raise ToolError("unknown_id")
        if rid in seen_ids or dish["name"] in seen_names:
            raise ToolError("duplicate")
        if (
            dish["name"] != ref["name"]
            or dish["ingredients"] != ref["ingredients"][:16]
            or dish["steps"] not in (ref["steps"][:6], ref["steps"][:8])
        ):
            raise ToolError("source_mismatch")
        if candidate_violates_taboos(ref, state.taboos, state.exceptions)[0]:
            raise ToolError("taboo")
        seen_ids.add(rid)
        seen_names.add(dish["name"])
        matched, missing = [], []
        for ingredient in ref["ingredients"]:
            present = any(pantry_food(p) in pantry_food(ingredient) for p in state.pantry)
            (matched if present else missing).append(ingredient)
        menu.append(
            dict(position=position, recipe_id=rid, name=dish["name"], matched=matched, missing=missing)
        )
        evidence.append(
            dict(
                recipe_id=rid, index_version=index_version, step_ids=list(range(1, len(dish["steps"]) + 1))
            )
        )
    if [d["recipe_id"] for d in menu] != state.last_recipe_ids or not seen_ids <= state.used_recipe_ids:
        raise ToolError("state_mismatch")
    return menu, evidence


class ToolRuntime:
    def __init__(self, source: RecipeSource, budget: Budget, planner="auto"):
        from .skills import Skills

        self.skills = Skills(planner, knowledge=getattr(source, "catalog", None) is not None)
        self.source = source
        self.knowledge_version = getattr(source, "knowledge_version", VERSION)
        self.index_version = source.index_version
        self.expand_queries = source.expand_queries
        self.budget = budget
        self.memory = None
        self.events = []
        self.eligible_ids = set()
        self.filtered = []
        self.constraint_events = []
        self.suggestions = []
        self.registry = {
            "search_recipes": self._search,
            "get_recipe": self._get,
            "get_substitution": self._substitution,
            "validate_menu": validate_menu,
        }

    def call(self, tool, **kwargs):
        self.skills.check_tool(tool)
        if tool not in self.registry:
            raise ToolError("unknown_tool")
        for attempt in range(1, self.budget.retries + 2):
            if len(self.events) >= self.budget.max_calls:
                raise ToolError("budget")
            event = {"tool": tool, "attempt": attempt, "outcome": "ok"}
            self.events.append(event)
            start = perf_counter()
            try:
                result = self.registry[tool](**kwargs)
                if tool == "search_recipes":
                    event.update(
                        ids=[r["recipe_id"] for r in result], views=sorted(kwargs["views"]), k=kwargs["k"]
                    )
                    if hasattr(result, "route"):
                        event["route"] = result.route
                        self.suggestions = getattr(result, "suggestions", [])
                        event["suggestion_ids"] = [r["recipe_id"] for r in self.suggestions]
                elif tool in ("get_recipe", "get_substitution"):
                    event["ids"] = list(result)
                return result
            except (TimeoutError, ConnectionError) as exc:
                event["outcome"] = "timeout" if isinstance(exc, TimeoutError) else "unavailable"
                if attempt > self.budget.retries:
                    raise ToolError(event["outcome"]) from exc
            except ToolError as exc:
                event["outcome"] = str(exc)
                raise
            except Exception as exc:
                event["outcome"] = "tool_error"
                raise ToolError("tool_error") from exc
            finally:
                event["ms"] = round((perf_counter() - start) * 1000, 3)

    def search(self, query, *, views, k):
        hits = self.call("search_recipes", query=query, views=views, k=k)
        self.eligible_ids.update(r["recipe_id"] for r in hits)
        return hits

    def _search(self, query, views, k):
        if not (
            isinstance(query, str)
            and 0 < len(query.strip()) <= 2048
            and isinstance(views, set)
            and views
            and views <= _VIEWS
            and type(k) is int
            and 0 < k <= 80
        ):
            raise ToolError("invalid_arguments")
        hits = _read(self.source.search, self.budget.timeout, query=query, views=views, k=k)
        suggestions = getattr(hits, "suggestions", [])
        if (
            not isinstance(hits, list)
            or not isinstance(suggestions, list)
            or len(suggestions) > k
            or (hits and suggestions)
        ):
            raise ToolError("malformed")
        if not all(
            _valid_recipe(r, "dish")
            and _valid_id(r.get("recipe_id"))
            and isinstance(r.get("score", 0), (int, float))
            and math.isfinite(r.get("score", 0))
            for r in [*hits, *suggestions]
        ):
            raise ToolError("malformed")
        return hits

    def _substitution(self, sources, old, new):
        catalog = getattr(self.source, "catalog", None)
        if not catalog or not 1 <= len(sources) <= 4 or set(sources) - self.eligible_ids:
            raise ToolError("invalid_edit_source")
        return _read(catalog.substitutions, self.budget.timeout, sources=sources, old=old, new=new)

    def lookup(self, ids):
        refs = self.call("get_recipe", ids=ids, lookup=True)
        self.eligible_ids.update(refs)
        return refs

    def _get(self, ids, lookup=False):
        if not (isinstance(ids, list) and 1 <= len(ids) <= 4 and all(map(_valid_id, ids))):
            raise ToolError("invalid_arguments")
        # Explicit menu reads count as evidence. The validator's own reads never do.
        reader = (
            getattr(self.source, "lookup", self.source.references) if lookup else self.source.references
        )
        refs = _read(reader, self.budget.timeout, ids=ids)
        if not isinstance(refs, dict) or set(refs) != set(ids):
            raise ToolError("unknown_id")
        if not all(_valid_recipe(r, "name") for r in refs.values()):
            raise ToolError("malformed")
        return refs

    def validate(self, raw, state, citations=()):
        refs = {}
        if (citations or (isinstance(raw, str) and raw.lstrip().startswith("{"))) and state.last_recipe_ids:
            refs = self.call("get_recipe", ids=state.last_recipe_ids)
        return self.call(
            "validate_menu",
            raw=raw,
            citations=citations,
            state=state,
            refs=refs,
            eligible_ids=self.eligible_ids,
            index_version=self.index_version,
        )
