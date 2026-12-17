# -*- coding: utf-8 -*-
"""
Dialogue state: multi-turn memory, pending task, and persistence.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional, Set

from .utils import dedup_keep_order


@dataclass
class PendingMenu:
    kind: str
    ids: List[int]
    index_version: str
    question: str
    positions: List[int] = field(default_factory=list)
    target_date: str | None = None


@dataclass
class DialogueState:
    # user memory
    pantry: List[str] = field(default_factory=list)
    taboos: List[str] = field(default_factory=list)

    people: int | None = None
    state_version: int = 0
    index_version: str | None = None
    invalid_recipe_ids: List[int] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    replacement_pending: bool = False
    pending_search: dict | None = None
    pending_edit: dict | None = None
    pending_menu: PendingMenu | None = None

    # The database profile is reloaded every turn. Only anonymous sessions keep a local copy.
    memory_owner: str | None = None
    memory_version: int = 0
    pending_date: str | None = None
    menu_date: str | None = None
    anonymous_profile: str | None = None
    meal_facts: list[dict] = field(default_factory=list)
    pending_memory: dict | None = None
    exceptions: dict[str, list[str]] = field(default_factory=dict)

    # pending slot collection
    pending_slots: Set[str] = field(default_factory=set)  # {"pantry","taboos"}
    pending_intent: Optional[str] = None  # "menu"/"how_to"/"health"/"rag_qa"
    pending_request: Optional[str] = None  # original request to resume
    pending_wants_new: bool = False

    # last executed task (for resuming on provide_info)
    last_task_intent: Optional[str] = None
    last_task_request: Optional[str] = None
    last_dish_query: Optional[str] = None
    last_recipe_ids: List[int] = field(default_factory=list)

    # avoid duplicates
    used_recipe_ids: Set[int] = field(default_factory=set)

    def menu_snapshot(self) -> dict:
        return {
            "last_recipe_ids": self.last_recipe_ids.copy(),
            "last_task_intent": self.last_task_intent,
            "last_task_request": self.last_task_request,
            "last_dish_query": self.last_dish_query,
            "index_version": self.index_version,
            "menu_date": self.menu_date,
        }

    def clear_pending(self) -> None:
        self.pending_slots.clear()
        self.pending_date = None
        self.pending_intent = None
        self.pending_request = None
        self.pending_wants_new = False

    def update_pantry(self, items: List[str]) -> None:
        self.pantry = dedup_keep_order(self.pantry + items)

    def update_taboos(self, items: List[str]) -> None:
        self.taboos = dedup_keep_order(self.taboos + items)

    def to_json(self) -> Dict[str, Any]:
        d = asdict(self)
        # sets -> lists
        d["pending_slots"] = sorted(list(self.pending_slots))
        d["used_recipe_ids"] = sorted(list(self.used_recipe_ids))
        return d

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "DialogueState":
        st = cls()
        st.state_version = int(d.get("state_version", 0))
        st.people = d.get("people")
        st.menu_date = d.get("menu_date")
        st.pending_date = d.get("pending_date")
        st.memory_owner = d.get("memory_owner")
        st.memory_version = int(d.get("memory_version", 0))
        st.anonymous_profile = d.get("anonymous_profile")
        st.meal_facts = list(d.get("meal_facts") or [])
        st.pending_search = d.get("pending_search")
        st.pending_edit = d.get("pending_edit")
        st.pending_memory = d.get("pending_memory")
        st.exceptions = dict(d.get("exceptions") or {})
        st.index_version = d.get("index_version")
        st.invalid_recipe_ids = list(d.get("invalid_recipe_ids") or [])
        st.history = list(d.get("history") or [])[-5:]
        st.replacement_pending = bool(d.get("replacement_pending"))
        if d.get("pending_menu"):
            st.pending_menu = PendingMenu(**d["pending_menu"])
        st.pantry = list(d.get("pantry") or [])
        st.taboos = list(d.get("taboos") or [])
        st.pending_slots = set(d.get("pending_slots") or [])
        st.pending_intent = d.get("pending_intent")
        st.pending_request = d.get("pending_request")
        st.pending_wants_new = bool(d.get("pending_wants_new", False))
        st.last_task_intent = d.get("last_task_intent")
        st.last_task_request = d.get("last_task_request")
        st.last_dish_query = d.get("last_dish_query")
        st.last_recipe_ids = list(d.get("last_recipe_ids") or [])
        st.used_recipe_ids = set(d.get("used_recipe_ids") or [])
        return st

    def save(self, path: Path) -> None:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as out:
            json.dump(self.to_json(), out, ensure_ascii=False, indent=2)
        Path(out.name).replace(path)

    @classmethod
    def load(cls, path: Path) -> "DialogueState":
        if not path.exists():
            return cls()
        obj = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_json(obj if isinstance(obj, dict) else {})
