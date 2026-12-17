"""Ablate cross-session sharing only. Score user-visible recommendations separately."""

from __future__ import annotations

import hashlib
from contextlib import closing
from importlib.resources import files
import json

from agentic_recipe.evals.cases import SUITES, digest, load_cases
from agentic_recipe.evals.runner import evaluate
from agentic_recipe.recipe_agent_v3.recipe_agent.demo import build_demo_store


def measurements(report):
    tasks, violations, isolation, expiry = {}, {}, {}, {}
    for case in report["cases"]:
        sessions = {}
        days = set()
        for number, turn in enumerate(case["turns"], 1):
            key = f"{case['id']}/{number}"
            actor = turn["actor"]
            prior = sessions.setdefault(actor, set())
            cross_session = bool(prior - {turn["session"]})
            prior.add(turn["session"])
            labels = turn["expected"]
            output = labels.get("output", {})
            issues = turn["issues"]
            if cross_session and ("recipe_ids" in output or labels["memory"]["status"] == "no_solution"):
                # Do not penalize the control arm for lacking the intended internal state.
                tasks[key] = turn["memory"]["status"] == labels["memory"]["status"] and not any(
                    i["stage"] not in {"memory", "state"} for i in issues
                )
            if labels["memory"]["status"] == "no_solution" or output.get("must_exclude"):
                dishes = turn["result"].get("dishes", []) if isinstance(turn["result"], dict) else []
                violations[key] = bool(dishes and labels["memory"]["status"] == "no_solution") or any(
                    i["check"] == "must_exclude" for i in issues
                )
            if case["category"] == "memory_isolation" and actor != case["turns"][0]["actor"]:
                # All secondary users in this suite start with no facts or feedback.
                profile = turn["memory"]
                isolation[key] = bool(
                    turn["state"]["taboos"]
                    or any(
                        profile[k]
                        for k in ("like", "dislike", "avoid", "allergy", "today", "feedback_count")
                    )
                )
            if case["category"] == "memory_expiry" and days and turn["day"] > min(days):
                expiry[key] = any(i["check"] in ("taboos_equals", "today") for i in issues)
            days.add(turn["day"])
    return tasks, {
        "cross_session_answers": {"passed": sum(tasks.values()), "total": len(tasks)},
        "forbidden_dish_probes": {"violations": sum(violations.values()), "total": len(violations)},
        "other_actor_profile_probes": {"unexpected": sum(isolation.values()), "total": len(isolation)},
        "post_expiry_state_probes": {"mismatches": sum(expiry.values()), "total": len(expiry)},
    }


def compare():
    spec = load_cases(SUITES["memory"])
    runs = []
    for share in (False, True):
        with closing(build_demo_store()) as store:
            report = evaluate(spec, mode="fts", store=store, share_profiles=share)
            runs.append(measurements(report))
    (before, baseline), (after, personal) = runs
    assert before.keys() == after.keys() and before
    assets = files("agentic_recipe.recipe_agent_v3.recipe_agent").joinpath("demo_recipes.json")
    return dict(
        cases_sha256=digest(spec["cases"]),
        recipes_sha256=hashlib.sha256(assets.read_bytes()).hexdigest(),
        session_only=baseline,
        personal=personal,
        fixed=sorted(k for k in before if not before[k] and after[k]),
        regressions=sorted(k for k in before if before[k] and not after[k]),
    )


if __name__ == "__main__":
    print(json.dumps(compare(), ensure_ascii=False, indent=2))
