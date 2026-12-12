#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Agent-level evaluation harness.

Goals
- Run multi-turn conversations through `recipe_agent.agent.agent_step`
- Check state updates (pantry/taboos), retrieval call behavior, output schema basics
- Produce a JSON summary + per-case diagnostics

Usage (example)
  python eval_agent.py \
    --cases agent_eval_cases.jsonl \
    --model_path ./Qwen3-0.6B \
    --emb_model_name ./src/agentic_recipe/RAG/bge-m3 \
    --db_path ./src/agentic_recipe/RAG/recipes_fts.sqlite \
    --faiss_index_path ./src/agentic_recipe/RAG/recipes_faiss.index \
    --meta_path ./src/agentic_recipe/RAG/recipes_meta.jsonl

Notes
- This is an **integration** evaluator: it uses your real local LLM + RAG store.
- For stable numbers, run with `--deterministic` and fix seeds.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from recipe_agent.agent import agent_step
from recipe_agent.llm import LLMConfig
from recipe_agent.rag_store import RAGStore
from recipe_agent.state import DialogueState


LOGGER = logging.getLogger("recipe_agent.eval_agent")


def _try_json_load(s: str) -> Optional[dict]:
    s = (s or "").strip()
    if not s:
        return None
    if not (s.startswith("{") and s.endswith("}")):
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


class StoreCallCounter:
    """Wrap a RAGStore and count calls to retrieval/search APIs."""
    def __init__(self, store: RAGStore):
        self._store = store
        self.calls: List[Tuple[str, float]] = []

    def _wrap(self, fn_name: str, fn):
        def _inner(*args, **kwargs):
            self.calls.append((fn_name, time.time()))
            return fn(*args, **kwargs)
        return _inner

    def install(self):
        # Patch the most common methods used by the agent.
        for name in ("retrieve_recipes", "search", "search_vec", "search_fts", "search_hybrid"):
            if hasattr(self._store, name):
                setattr(self._store, name, self._wrap(name, getattr(self._store, name)))
        return self

    @property
    def store(self) -> RAGStore:
        return self._store

    def pop_delta(self, last_n: int) -> int:
        """Return #calls since last_n."""
        return max(0, len(self.calls) - last_n)


def _guess_default_paths() -> Dict[str, str]:
    """
    Best-effort defaults (works when running from repo root).
    You can still override via CLI.
    """
    # Common layout: ./src/agentic_recipe/RAG/...
    base = Path(".").resolve()
    candidates = [
        base / "src" / "agentic_recipe" / "RAG",
        base / "src" / "agentic_recipe" / "RAG" / "rag_out",
        base / "RAG",
        base / "rag_out",
    ]
    rag_dir = next((p for p in candidates if p.exists()), None)
    out: Dict[str, str] = {}
    if rag_dir:
        # choose files if present
        db = rag_dir / "recipes_fts.sqlite"
        faiss = rag_dir / "recipes_faiss.index"
        meta = rag_dir / "recipes_meta.jsonl"
        if db.exists(): out["db_path"] = str(db)
        if faiss.exists(): out["faiss_index_path"] = str(faiss)
        if meta.exists(): out["meta_path"] = str(meta)

        emb = rag_dir / "bge-m3"
        if emb.exists(): out["emb_model_name"] = str(emb)

    # model dir candidates
    for p in [base / "Qwen3-0.6B", base / "models" / "Qwen3-0.6B"]:
        if p.exists():
            out["model_path"] = str(p)
            break
    return out


def _check_unique_dishes(parsed: dict) -> bool:
    dishes = parsed.get("dishes") if isinstance(parsed, dict) else None
    if not isinstance(dishes, list):
        return False
    names = [d.get("name") for d in dishes if isinstance(d, dict)]
    names = [n for n in names if isinstance(n, str) and n.strip()]
    return len(names) == len(set(names))


def _run_checks(
    *,
    case_id: str,
    turn_idx: int,
    output_text: str,
    parsed: Optional[dict],
    state: DialogueState,
    retrieval_delta: int,
    checks: Dict[str, Any],
) -> List[str]:
    fails: List[str] = []

    def fail(msg: str):
        fails.append(f"[{case_id}][turn={turn_idx}] {msg}")

    # 1) state checks
    if "state_pantry_contains" in checks:
        want = checks["state_pantry_contains"]
        got = set(state.pantry)
        for x in want:
            if x not in got:
                fail(f"pantry missing: {x} (got={sorted(got)})")

    if "state_taboos_contains" in checks:
        want = checks["state_taboos_contains"]
        got = set(state.taboos)
        for x in want:
            if x not in got:
                fail(f"taboos missing: {x} (got={sorted(got)})")

    if "pending_slots_equals" in checks:
        want = sorted(checks["pending_slots_equals"])
        got = sorted(state.pending_slots)
        if want != got:
            fail(f"pending_slots mismatch: want={want} got={got}")

    if "last_task_intent_equals" in checks:
        want = checks["last_task_intent_equals"]
        if state.last_task_intent != want:
            fail(f"last_task_intent mismatch: want={want} got={state.last_task_intent}")

    # 2) retrieval behavior
    if checks.get("no_retrieval") is True and retrieval_delta > 0:
        fail(f"expected no retrieval, but retrieval calls increased by {retrieval_delta}")

    if "min_retrieval_calls" in checks:
        want = int(checks["min_retrieval_calls"])
        if retrieval_delta < want:
            fail(f"expected retrieval_delta >= {want}, got {retrieval_delta}")

    # 3) output checks
    if "output_contains" in checks:
        sub = str(checks["output_contains"])
        if sub not in (output_text or ""):
            fail(f"output does not contain '{sub}'")

    if "dish_count_equals" in checks:
        n = int(checks["dish_count_equals"])
        if not parsed or "dishes" not in parsed or not isinstance(parsed["dishes"], list):
            fail(f"expected JSON with dishes list, got: {output_text[:200]}")
        else:
            if len(parsed["dishes"]) != n:
                fail(f"dish count mismatch: want={n} got={len(parsed['dishes'])}")

    if checks.get("dishes_unique_names") is True:
        if not parsed:
            fail("expected JSON output for unique dishes check")
        elif not _check_unique_dishes(parsed):
            fail("dishes are not unique by name (or missing names)")

    if "used_recipe_ids_min_size" in checks:
        n = int(checks["used_recipe_ids_min_size"])
        if len(state.used_recipe_ids) < n:
            fail(f"used_recipe_ids too small: want>={n} got={len(state.used_recipe_ids)}")

    return fails


def load_cases(path: str) -> List[dict]:
    cases: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cases.append(json.loads(line))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=str, default="agent_eval_cases.jsonl", help="JSONL cases file")
    parser.add_argument("--report", type=str, default="agent_eval_report.json", help="Output report json")
    parser.add_argument("--max_cases", type=int, default=0, help="0=all, else limit cases")
    parser.add_argument("--seed", type=int, default=42)

    # model + rag
    defaults = _guess_default_paths()
    parser.add_argument("--model_path", type=str, default=defaults.get("model_path", ""), help="Local HF model dir")
    parser.add_argument("--emb_model_name", type=str, default=defaults.get("emb_model_name", ""), help="Embedding model (bge-m3 dir or HF name)")
    parser.add_argument("--db_path", type=str, default=defaults.get("db_path", ""), help="SQLite FTS db path")
    parser.add_argument("--faiss_index_path", type=str, default=defaults.get("faiss_index_path", ""), help="FAISS index path")
    parser.add_argument("--meta_path", type=str, default=defaults.get("meta_path", ""), help="recipes_meta.jsonl path")

    parser.add_argument("--k", type=int, default=12, help="RAG top-k to fetch")
    parser.add_argument("--deterministic", action="store_true", help="Greedy-ish decode for stability (best-effort)")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not args.model_path:
        raise SystemExit("ERROR: --model_path is required (cannot guess).")
    if not args.emb_model_name:
        raise SystemExit("ERROR: --emb_model_name is required (cannot guess).")
    if not args.db_path or not args.faiss_index_path or not args.meta_path:
        raise SystemExit("ERROR: --db_path/--faiss_index_path/--meta_path are required (cannot guess).")

    LOGGER.info("Loading tokenizer/model from %s", args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    llm_cfg = LLMConfig(max_new_tokens=256)
    if args.deterministic:
        # best-effort: many HF models treat do_sample=False as deterministic.
        llm_cfg.do_sample = False
        llm_cfg.temperature = None
        llm_cfg.top_p = None
        llm_cfg.top_k = None

    LOGGER.info("Loading RAGStore db=%s faiss=%s meta=%s emb=%s", args.db_path, args.faiss_index_path, args.meta_path, args.emb_model_name)
    store = RAGStore(
        db_path=args.db_path,
        faiss_index_path=args.faiss_index_path,
        meta_path=args.meta_path,
        emb_model_name=args.emb_model_name,
        k=args.k,
    )
    counter = StoreCallCounter(store).install()

    cases = load_cases(args.cases)
    if args.max_cases and args.max_cases > 0:
        cases = cases[: args.max_cases]

    total_turns = 0
    total_fails: List[str] = []
    case_reports: List[dict] = []

    for case in cases:
        case_id = case.get("case_id") or case.get("name") or f"case_{len(case_reports)}"
        LOGGER.info("Running case=%s", case_id)

        # fresh conversation
        state = DialogueState()
        # optionally pre-seed memory
        if "init_state" in case:
            init = case["init_state"]
            state.pantry = list(init.get("pantry", []))
            state.taboos = list(init.get("taboos", []))
            state.pending_slots = list(init.get("pending_slots", state.pending_slots))

        case_fail: List[str] = []
        turn_reports: List[dict] = []
        call_len = len(counter.calls)

        for t, turn in enumerate(case.get("turns", [])):
            user = turn["user"]
            checks = turn.get("checks", {})

            before_used = set(state.used_recipe_ids)
            before_calls = len(counter.calls)

            out = agent_step(state, counter.store, tokenizer, model, user, llm_cfg)
            parsed = _try_json_load(out)

            retrieval_delta = len(counter.calls) - before_calls
            after_used = set(state.used_recipe_ids)

            fails = _run_checks(
                case_id=case_id,
                turn_idx=t,
                output_text=out,
                parsed=parsed,
                state=state,
                retrieval_delta=retrieval_delta,
                checks=checks,
            )
            case_fail.extend(fails)

            turn_reports.append(
                {
                    "turn": t,
                    "user": user,
                    "output_is_json": parsed is not None,
                    "retrieval_delta": retrieval_delta,
                    "used_recipe_ids_delta": len(after_used) - len(before_used),
                    "state": {
                        "pantry": list(state.pantry),
                        "taboos": list(state.taboos),
                        "pending_slots": list(state.pending_slots),
                        "last_task_intent": state.last_task_intent,
                        "used_recipe_ids_size": len(state.used_recipe_ids),
                    },
                    "fails": fails,
                }
            )
            total_turns += 1

        case_reports.append(
            {
                "case_id": case_id,
                "fails": case_fail,
                "turns": turn_reports,
            }
        )
        total_fails.extend(case_fail)

    summary = {
        "cases": len(cases),
        "turns": total_turns,
        "fails": len(total_fails),
        "pass_rate_turn": (total_turns - len(total_fails)) / max(1, total_turns),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
    }
    report = {
        "summary": summary,
        "case_reports": case_reports,
        "all_failures": total_fails[:2000],  # cap
    }

    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Done. Summary: %s", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
