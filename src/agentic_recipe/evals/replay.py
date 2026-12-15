"""Capture the demo index boundary, underneath scripted faults and above SQLite."""

from __future__ import annotations

from collections import Counter
import json

from .cases import digest
from .reporter import save


class CandidateTape:
    expand_queries = False
    index_version = "demo-v1"

    def __init__(self, config, *, store=None, path=None):
        self.store = store
        self.calls = store.calls if store else Counter()
        self.config = config
        self.turns = {}
        self.refs = {}
        self.seen = set()
        if store is None:
            tape = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(tape, dict) or tape.get("config") != config:
                raise ValueError("回放的题单、数据指纹或配置不匹配")
            if tape.get("sha256") != digest([tape["turns"], tape["refs"]]):
                raise ValueError("固定候选文件校验失败")
            self.turns = tape["turns"]
            self.refs = tape["refs"]
        else:
            ids = [row[0] for row in store.conn.execute("SELECT recipe_id FROM recipes")]
            self.refs = {str(k): v for k, v in store.references(ids).items()}

    def begin(self, case_id, number):
        self.key = f"{case_id}/{number}"
        self.seen.add(self.key)
        self.cursor = 0
        self.mismatch = False
        if self.store is not None:
            self.turns[self.key] = {"calls": []}
        self.turn = self.turns[self.key]

    def search(self, query, *, views, k):
        signature = digest([query, sorted(views), k])
        calls = self.turn["calls"]
        if self.store is not None:
            hits = self.store.search(query, views=views, k=k)
            calls.append({"signature": signature, "hits": hits})
            return hits
        if self.cursor >= len(calls) or calls[self.cursor]["signature"] != signature:
            self.mismatch = True
            raise ValueError("回放检索参数不同")
        self.cursor += 1
        return calls[self.cursor - 1]["hits"]

    def references(self, ids):
        if self.store is not None:
            return self.store.references(ids)
        return {rid: self.refs[str(rid)] for rid in ids if str(rid) in self.refs}

    def end(self, log):
        # Wall time, trace ID and actual SQLite counters deliberately differ.
        trace = log["trace"] or {}
        decision = digest(
            {
                **{k: log[k] for k in ("intent", "state", "result", "events", "lookup_ids", "issues")},
                "memory": log.get("memory"),
                **{k: trace.get(k) for k in ("status", "evidence", "filtered", "warnings")},
            }
        )
        if self.store is not None:
            self.turn["decision"] = decision
        elif self.mismatch or self.cursor != len(self.turn["calls"]) or decision != self.turn["decision"]:
            raise ValueError(f"{self.key} 的检索调用、状态、回答或判定与录制不一致")

    def finish(self, path):
        if self.seen != self.turns.keys():
            raise ValueError("回放轮次与录制不符")
        if self.store is not None:
            save(
                {
                    "config": self.config,
                    "turns": self.turns,
                    "refs": self.refs,
                    "sha256": digest([self.turns, self.refs]),
                },
                path,
            )
