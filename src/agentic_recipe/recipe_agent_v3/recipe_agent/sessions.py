"""Bounded single-process sessions. Pin a key while requests run or wait for its lock."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic

from fastapi import HTTPException

from .state import DialogueState


@dataclass
class Session:
    state: DialogueState = field(default_factory=DialogueState)
    responses: OrderedDict = field(default_factory=OrderedDict)
    citations: OrderedDict = field(default_factory=OrderedDict)


@dataclass
class _Slot:
    lock: Lock = field(default_factory=Lock)
    session: Session | None = None
    users: int = 0
    touched: float = 0


class Sessions:
    def __init__(self, capacity=256, ttl=3600):
        self.lock = Lock()
        self.entries = {}
        self.capacity, self.ttl = capacity, ttl

    def _expire(self):
        now = monotonic()
        expired = [k for k, v in self.entries.items() if not v.users and now - v.touched >= self.ttl]
        for key in expired:
            del self.entries[key]

    def count(self):
        with self.lock:
            self._expire()
            return sum(v.session is not None for v in self.entries.values())

    @contextmanager
    def acquire(self, key):
        with self.lock:
            self._expire()
            if key not in self.entries and len(self.entries) >= self.capacity:
                # Never silently evict an unexpired session (including its retry keys).
                raise HTTPException(503, "Session capacity reached")
            slot = self.entries.setdefault(key, _Slot())
            slot.users += 1
        try:
            with slot.lock:
                yield slot
        finally:
            with self.lock:
                slot.users -= 1
                slot.touched = monotonic()
                if not slot.users and slot.session is None:
                    del self.entries[key]
