"""Per-turn tool spy and scripted failures. No retries or recovery in the evaluator."""

from __future__ import annotations

from copy import deepcopy

from agentic_recipe.knowledge.constraints import VERSION
from agentic_recipe.recipe_agent_v3.recipe_agent.rag_store import RAGStore


class EvaluationSource:
    def __init__(self, store: RAGStore | None, fixtures: list[dict], limit: int | None, faults=()):
        self.store = store
        self.generator = getattr(store, "generator", None)
        self.skill_guidance = getattr(store, "skill_guidance", True)
        self.catalog = getattr(store, "catalog", None)
        self.knowledge_version = getattr(store, "knowledge_version", VERSION)
        self.index_version = store.index_version if store is not None else "fixed-v1"
        self.lookups: list[int] = []
        self.fixtures = fixtures
        self.limit = limit
        self.expand_queries = store is None or store.expand_queries
        self.events: list[dict] = []
        self.faults = tuple(faults)

    def search(self, query: str, *, views: set[str], k: int) -> list[dict]:
        i = len(self.events)
        fault = self.faults[i] if i < len(self.faults) else None
        event = {
            "tool": "search_recipes",
            "query": query,
            "views": sorted(views),
            "k": self.limit or k,
            "fault": fault,
            "outcome": "error",
            "ids": [],
        }
        self.events.append(event)
        if fault == "timeout":
            raise TimeoutError("injected timeout")
        if fault == "unavailable":
            raise ConnectionError("injected outage")
        if fault == "malformed":
            event["outcome"] = "malformed"
            return [{"invalid_payload": True}]
        if fault == "empty":
            event["outcome"] = "empty"
            return []
        if self.store is None:
            hits = deepcopy(self.fixtures)
        else:
            hits = self.store.search(query, views=views, k=self.limit or k)
        if self.limit:
            hits = hits[: self.limit]
        if fault == "unknown_id":
            if not hits:
                raise ValueError("注入错误 ID 时必须有真实候选")
            hits = [{**hits[0], "recipe_id": 999999999}]
        event["ids"] = [c["recipe_id"] for c in hits]
        event["outcome"] = "unknown_id" if fault == "unknown_id" else ("ok" if hits else "empty")
        return hits

    def lookup(self, ids: list[int]) -> dict[int, dict]:
        refs = self.references(ids)
        self.lookups.extend(refs)
        return refs

    def references(self, ids: list[int]) -> dict[int, dict]:
        # Read from the underlying source, never trust injected tool content.
        if self.store is None:
            return {
                c["recipe_id"]: {"name": c["dish"], "ingredients": c["ingredients"], "steps": c["steps"]}
                for c in self.fixtures
                if c["recipe_id"] in ids
            }
        return self.store.references(ids)
