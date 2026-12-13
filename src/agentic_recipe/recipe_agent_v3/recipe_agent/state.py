# -*- coding: utf-8 -*-
"""
Dialogue state: multi-turn memory, pending task, and persistence.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .utils import dedup_keep_order


@dataclass
class DialogueState:
    # user memory
    pantry: List[str] = field(default_factory=list)
    taboos: List[str] = field(default_factory=list)

    # pending slot collection
    pending_slots: Set[str] = field(default_factory=set)        # {"pantry","taboos"}
    pending_intent: Optional[str] = None                        # "menu"/"how_to"/"health"/"rag_qa"
    pending_request: Optional[str] = None                       # original request to resume
    pending_wants_new: bool = False

    # last executed task (for resuming on provide_info)
    last_task_intent: Optional[str] = None
    last_task_request: Optional[str] = None
    last_dish_query: Optional[str] = None
    last_recipe_ids: List[int] = field(default_factory=list)

    # avoid duplicates
    used_recipe_ids: Set[int] = field(default_factory=set)

    def clear_pending(self) -> None:
        self.pending_slots.clear()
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
        path.write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "DialogueState":
        if not path.exists():
            return cls()
        obj = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_json(obj if isinstance(obj, dict) else {})
