"""Backward-compatible script and imports for the v3 evaluator."""

from __future__ import annotations

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agentic_recipe.evals.cases import load_cases, turn_checks
from agentic_recipe.evals.cli import main
from agentic_recipe.evals.graders import Observation, grade
from agentic_recipe.evals.reporter import compare_cases
from agentic_recipe.evals.runner import evaluate
from agentic_recipe.evals.source import EvaluationSource

__all__ = [
    "EvaluationSource",
    "check_turn",
    "compare_cases",
    "evaluate",
    "load_cases",
    "main",
    "turn_checks",
]


def check_turn(expected, state, raw, before, calls):
    """The pinned historical replay predates per-call evidence and routing events."""
    if not {"state", "tools", "output", "retrieval", "intent"}.intersection(expected):
        expected = turn_checks(expected)
    events = [
        {"tool": "search_recipes", "ids": [], "views": [], "query": "", "outcome": "ok"}
        for _ in range(calls)
    ]
    obs = Observation(raw, state.to_json(), before, events=events)
    return [e.message for e in grade(expected, obs)]


if __name__ == "__main__":
    raise SystemExit(main())
