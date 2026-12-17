"""Opt-in user profiles. Store current structured facts, never raw dialogue."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
import hashlib
import json
from pathlib import Path
import sqlite3
from threading import RLock
from uuid import uuid4

from .food_filter import canonical_food
from ...knowledge.constraints import canonical


class ProfileConflict(RuntimeError):
    """Another turn changed this profile while the current turn was planning."""


@dataclass(frozen=True)
class Fact:
    entity: str
    category: str
    scope: str = "persistent"
    subject: str = "self"
    expires_on: str | None = None
    source: str = "explicit"
    parent: str | None = None
    starts_on: str | None = None

    @property
    def key(self):
        return (
            canonical(canonical_food(self.entity))
            if self.category in {"allergy", "avoid", "allow", "exception"}
            else canonical_food(self.entity)
        )


@dataclass
class Profile:
    version: int = 0
    facts: list[Fact] = field(default_factory=list)
    feedback: list[dict] = field(default_factory=list)

    def encode(self):
        return json.dumps(
            dict(facts=[asdict(f) for f in self.facts], feedback=self.feedback),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def decode(cls, version, data):
        obj = json.loads(data)
        return cls(version, [Fact(**record) for record in obj["facts"]], obj["feedback"])

    def expire(self, today: date):
        self.facts = [f for f in self.facts if not f.expires_on or f.expires_on > today.isoformat()]


class MemoryStore:
    """One row per principal. Check versions even on reads before publishing a menu."""

    def __init__(self, path):
        if str(path) != ":memory:":
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(mode=0o600, exist_ok=True)
        self._lock = RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        with self.db:
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS memory_meta (id INTEGER PRIMARY KEY, instance TEXT)"
            )
            self.db.execute("INSERT OR IGNORE INTO memory_meta VALUES (1, ?)", (uuid4().hex,))
            self.instance = self.db.execute("SELECT instance FROM memory_meta WHERE id=1").fetchone()[0]
            self.db.execute("""CREATE TABLE IF NOT EXISTS profiles (
                owner TEXT PRIMARY KEY, version INTEGER NOT NULL, document TEXT NOT NULL)""")

    def user(self, name: str) -> UserMemory:
        if not name.strip() or name.strip() != name or len(name) > 128:
            raise ValueError("无效的用户标识")
        owner = hashlib.sha256(f"{self.instance}:{name}".encode()).hexdigest()
        return UserMemory(self, owner)

    def close(self):
        self.db.close()


@dataclass(frozen=True)
class UserMemory:
    store: MemoryStore
    owner: str

    def read(self) -> Profile:
        with self.store._lock:
            row = self.store.db.execute(
                "SELECT version,document FROM profiles WHERE owner=?", (self.owner,)
            ).fetchone()
            return Profile.decode(*row) if row else Profile()

    def commit(self, profile: Profile) -> int:
        db = self.store.db
        with self.store._lock, db:
            db.execute("BEGIN IMMEDIATE")
            current = self.read()
            if current.version != profile.version:
                raise ProfileConflict("个人记忆已更新，请重新提交本轮请求")
            doc = profile.encode()
            if current.encode() == doc:
                return current.version
            db.execute(
                """INSERT INTO profiles VALUES (?,?,?)
                ON CONFLICT(owner) DO UPDATE SET version=excluded.version,document=excluded.document""",
                (self.owner, current.version + 1, doc),
            )
            return current.version + 1
