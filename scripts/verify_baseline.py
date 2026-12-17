"""Re-run the pinned pre-refactor dialogue with no checkout, GPU or model downloads."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agentic_recipe.recipe_agent_v3.eval_agent import check_turn, load_cases, turn_checks
from agentic_recipe.recipe_agent_v3.recipe_agent import llm, rag_store

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "47ff1e94175f067386f1c636e17d639c73ff528d"
SOURCE = "src/agentic_recipe/recipe_agent_v3/recipe_agent"


def verify(agent):
    examples = ROOT / "docs/examples"
    spec = load_cases(examples / "dialogue-cases.json")
    saved = json.loads((examples / "dialogue-baseline.json").read_text(encoding="utf-8"))
    if saved["commit"] != COMMIT:
        raise ValueError("基线提交不匹配")

    passed, turns, failed_turns = 0, 0, 0
    for case, old in zip(spec["cases"], saved["cases"], strict=True):
        pool = [c for c in spec["candidates"] if "pool" not in case or c["recipe_id"] in case["pool"]]
        state = agent.DialogueState()

        def lookup(*args, exclude_recipe_ids, pool=pool, **kwargs):
            return [c for c in pool if c["recipe_id"] not in exclude_recipe_ids]

        with patch.object(agent, "retrieve_recipes", side_effect=lookup) as search:
            failures = 0
            for turn, record in zip(case["turns"], old["turns"], strict=True):
                before = set(state.used_recipe_ids)
                count = search.call_count
                raw = agent.agent_step(state, None, None, None, user_text=turn["user"])
                calls = search.call_count - count
                result = json.loads(raw) if raw.startswith("{") else raw
                if (case["id"], turn["user"], state.to_json(), result, calls) != (
                    old["id"],
                    record["user"],
                    record["state"],
                    record["result"],
                    record["retrieval_calls"],
                ):
                    raise ValueError(f"{case['id']} 的原始回放与保存记录不一致")
                # The old wire format only kept IDs in state. Adapt a copy *after* comparison.
                if isinstance(result, dict):
                    for dish, rid in zip(result["dishes"], state.last_recipe_ids, strict=True):
                        dish["recipe_id"] = rid
                    raw = json.dumps(result, ensure_ascii=False)
                errors = check_turn(turn_checks(turn), state, raw, before, calls)
                if bool(errors) != bool(record["failures"]):
                    raise ValueError(f"{case['id']} 的逐轮判定与基线不一致")
                turns += 1
                failures += bool(errors)
            if (failures == 0) != old["passed"]:
                raise ValueError(f"{case['id']} 的整段判定与基线不一致")
            failed_turns += failures
            passed += failures == 0
    print(
        f"{COMMIT[:7]}  对话 {passed}/{len(saved['cases'])}  轮次 {turns - failed_turns}/{turns}  逐轮记录一致"
    )


def main():
    with TemporaryDirectory() as tmp:
        package = Path(tmp) / "legacy_recipe"
        package.mkdir()
        for module in ("__init__", "agent", "state", "food_filter", "utils", "prompts"):
            filename = module + ".py"
            result = subprocess.run(
                ["git", "show", f"{COMMIT}:{SOURCE}/{filename}"], cwd=ROOT, capture_output=True
            )
            if result.returncode:
                raise SystemExit(f"需要包含原始提交 {COMMIT} 的本地 Git 历史。")
            (package / filename).write_bytes(result.stdout)
        # The original logic is unchanged. Replace only its unused ML imports and retrieval boundary.
        sys.path.insert(0, tmp)
        with patch.dict(sys.modules, {"legacy_recipe.llm": llm, "legacy_recipe.rag_store": rag_store}):
            from legacy_recipe import agent

            with (
                patch.object(agent, "llm_router", side_effect=AssertionError("unexpected router")),
                patch.object(
                    agent, "llm_select_recipes", side_effect=AssertionError("unexpected selector")
                ),
            ):
                verify(agent)


if __name__ == "__main__":
    main()
