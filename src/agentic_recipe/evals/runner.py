"""Replay each case with isolated sessions. Faults affect the agent, never the labels."""

from __future__ import annotations

from collections import Counter
from contextlib import closing, nullcontext
from dataclasses import asdict
from datetime import date, timedelta

from agentic_recipe.recipe_agent_v3.recipe_agent.agent import agent_step
from agentic_recipe.recipe_agent_v3.recipe_agent.llm import LLMConfig
from agentic_recipe.recipe_agent_v3.recipe_agent.memory_store import MemoryStore
from agentic_recipe.recipe_agent_v3.recipe_agent.rag_store import RAGStore
from agentic_recipe.recipe_agent_v3.recipe_agent.renderer import try_parse_agent_json
from agentic_recipe.recipe_agent_v3.recipe_agent.state import DialogueState

from .cases import turn_checks
from .graders import Failure, Observation, grade, grade_memory
from .replay import CandidateTape
from .reporter import summarize
from .source import EvaluationSource


def run_turn(turn, state, source, tokenizer, model, cfg, user=None, day=None, planner="auto"):
    expected = turn_checks(turn)
    before = set(state.used_recipe_ids)
    active_ids = set(state.last_recipe_ids)
    prior_choices = set((state.pending_search or {}).get("ids", []))
    undo_ids = set(state.history[-1]["last_recipe_ids"]) if state.history else set()
    calls = source.store.calls if source.store is not None else Counter()
    start = calls.copy()
    intents, traces = [], []
    errors = []
    raw = ""
    try:
        raw = agent_step(
            state,
            source,
            tokenizer,
            model,
            user_text=turn["user"],
            llm_cfg=cfg,
            on_intent=intents.append,
            on_trace=traces.append,
            user_memory=user,
            day=day,
            **({"planner": planner} if planner != "auto" else {}),
        )
        if not isinstance(raw, str) or not raw.strip():
            errors.append(Failure("output", "empty", "未返回有效的文本或菜谱"))
            raw = ""
    except Exception as exc:
        # Keep the real state after a failure. Never turn exceptions into a valid refusal.
        stage = (
            "tools"
            if source.events and source.events[-1]["outcome"] in {"error", "malformed"}
            else "runtime"
        )
        errors.append(Failure(stage, "exception", f"未处理的 {type(exc).__name__}"))
    if len(source.events) < len(source.faults):
        errors.append(Failure("tools", "faults", "指定的故障序列没有全部触发"))
    parsed = try_parse_agent_json(raw)
    refs = {}
    if parsed:
        ids = [
            d["recipe_id"]
            for d in parsed["dishes"]
            if isinstance(d, dict) and type(d.get("recipe_id")) is int
        ]
        if ids and (expected.get("output", {}).get("require_evidence") or source.faults):
            refs = source.references(ids)
            if source.faults and set(ids) - refs.keys():
                errors.append(Failure("evidence", "recipe_id", "故障中返回的 ID 不存在于原始库"))
    if "status" in expected and (not traces or traces[-1]["status"] != expected["status"]):
        errors.append(Failure("output", "status", "回答状态不符"))
    if "suggests" in expected.get("output", {}):
        from agentic_recipe.ingredients import normalized

        pending = state.pending_search or {}
        titles = {normalized(ref["name"]) for ref in source.references(pending.get("ids", [])).values()}
        if not titles.intersection(map(normalized, expected["output"]["suggests"])) or parsed:
            errors.append(Failure("retrieval", "suggests", "没有澄清到目标菜名"))
    if "step_source" in expected.get("output", {}):
        pos, step = expected["output"]["step_source"]
        evidence = traces[-1]["evidence"] if traces else []
        rid = state.last_recipe_ids[pos - 1] if pos <= len(state.last_recipe_ids) else None
        steps = source.references([rid]).get(rid, {}).get("steps", []) if rid else []
        if (
            not rid
            or rid not in active_ids
            or step > len(steps)
            or steps[step - 1] not in raw
            or evidence != [dict(recipe_id=rid, index_version=source.index_version, step_ids=[step])]
        ):
            errors.append(Failure("evidence", "step_source", "步骤与所指菜谱不符"))
    # A lookup can justify retaining or restoring an existing dish, never a fresh recommendation.
    intent = intents[-1] if intents else None
    allowed = undo_ids if intent == "undo" else active_ids if intent in {"replace", "follow_up"} else set()
    if intent == "how_to":
        allowed = prior_choices
    obs = Observation(
        raw,
        state.to_json(),
        before,
        intent,
        source.events,
        refs,
        allowed.intersection(source.lookups),
        corpus=bool(getattr(source.store, "manifest", None)),
    )
    errors.extend(grade(expected, obs))
    observed = {}
    if user:
        profile = user.read()
        observed = {
            kind: sorted(f.entity for f in profile.facts if f.category == kind and f.scope == "persistent")
            for kind in ("allergy", "avoid", "like", "dislike")
        }
        observed.update(
            version=profile.version,
            status=traces[-1]["status"] if traces else None,
            today=sorted(
                f.entity for f in profile.facts if f.scope == "day" and f.starts_on == day.isoformat()
            ),
            feedback_count=len(profile.feedback),
        )
        errors.extend(grade_memory(expected["memory"], observed))
    # Do not put per-database identity keys or serialized profiles in evaluation reports.
    obs.state.pop("memory_owner", None)
    obs.state.pop("anonymous_profile", None)
    delta = calls - start
    return {
        "user": turn["user"],
        **({"actor": turn["actor"], "day": day.isoformat(), "memory": observed} if user else {}),
        "expected": expected,
        "planned_faults": list(source.faults),
        "session": turn.get("session", "default"),
        "intent": obs.intent,
        "state": obs.state,
        "result": parsed or raw,
        "events": source.events,
        "lookup_ids": source.lookups,
        "trace": traces[-1] if traces else None,
        "failures": [e.message for e in errors],
        "issues": [asdict(e) for e in errors],
        "retrieval_calls": len(source.events),
        "fts_calls": delta["fts"],
        "vector_calls": delta["vector"],
    }


def evaluate(
    spec: dict,
    *,
    mode: str,
    store: RAGStore | CandidateTape | None = None,
    tokenizer=None,
    model=None,
    cfg: LLMConfig | None = None,
    limit: int | None = None,
    share_profiles: bool = True,
    retain_pending: bool = True,
    planner: str = "auto",
) -> dict:
    if mode == "corpus" and (store is None or store.index_version != spec.get("dataset_version")):
        raise ValueError("下厨房题单与本地索引指纹不匹配")
    if mode not in ("fixed", "fts", "full", "corpus") or (mode == "fixed") != (store is None):
        raise ValueError("评测模式与检索库不匹配")
    if not spec.get("cases"):
        raise ValueError("评测集为空")
    if mode == "fixed" and "candidates" not in spec:
        raise ValueError("固定候选模式需要 candidates")
    if mode != "fixed" and "candidates" in spec:
        raise ValueError("真实检索评测不接受固定候选，请使用独立题单")
    if mode != spec.get("mode", mode):
        raise ValueError("模式与题单不匹配")
    reports = []
    traces = {}
    for case in spec["cases"]:
        sessions = {}
        fixtures = [
            c for c in spec.get("candidates", []) if "pool" not in case or c["recipe_id"] in case["pool"]
        ]
        logs = []
        offset = 0
        resources = (
            closing(MemoryStore(":memory:"))
            if case.get("category", "").startswith("memory_")
            else nullcontext()
        )
        with resources as db:
            for turn in case["turns"]:
                user = None
                if db:
                    principal = turn["actor"]
                    if not share_profiles:
                        principal += "|" + turn.get("session", "default")
                    user = db.user(principal)
                offset = turn.get("day", offset)
                day = date(2026, 1, 1) + timedelta(days=offset)
                key = (turn.get("actor"), turn.get("session", "default"))
                if key not in sessions:
                    sessions[key] = DialogueState.from_json(case.get("init_state", {}))
                if not retain_pending:
                    sessions[key].clear_pending()
                    sessions[key].pending_search = None
                    sessions[key].pending_menu = None
                    sessions[key].pending_edit = None
                if turn.get("restore"):
                    sessions[key] = DialogueState.from_json(sessions[key].to_json())
                if isinstance(store, CandidateTape):
                    store.begin(case["id"], len(logs) + 1)
                source = EvaluationSource(store, fixtures, limit, turn.get("faults", []))
                log = run_turn(turn, sessions[key], source, tokenizer, model, cfg, user, day, planner)
                if isinstance(store, CandidateTape):
                    store.end(log)
                traces.setdefault(case["id"], []).append(log.pop("trace"))
                logs.append(log)
        reports.append(
            {
                "id": case["id"],
                "goal": case.get("goal", ""),
                "category": case.get("category", "legacy"),
                "priority": case.get("priority", "unrated"),
                "passed": not any(t["failures"] for t in logs),
                "turns": logs,
            }
        )
    return {**summarize(reports, mode), "traces": traces}
