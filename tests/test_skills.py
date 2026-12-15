"""Exercise public turn boundary, skill loading, budget policy and independent search oracle."""

from copy import deepcopy
from itertools import combinations
from pathlib import Path
import json
import pytest

from agentic_recipe.recipe_agent_v3.recipe_agent import skills
from agentic_recipe.recipe_agent_v3.recipe_agent.harness import run_turn
from agentic_recipe.recipe_agent_v3.recipe_agent.skills import Skills
from agentic_recipe.recipe_agent_v3.recipe_agent.state import DialogueState
from agentic_recipe.recipe_agent_v3.recipe_agent.tools import Budget, ToolError, ToolRuntime

PATHS = {"S": "recipe-search", "P": "meal-planning", "E": "recipe-adaptation"}
BASE = Path("src/agentic_recipe/recipe_agent_v3/recipe_agent/skills")
CASES = [
    case
    for name in PATHS.values()
    for case in json.loads((BASE / name / "tests/cases.json").read_text(encoding="utf8"))
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_skill_contracts(case, store):
    state = DialogueState()
    for text in case["turns"]:
        state = DialogueState.from_json(state.to_json())
        old = state.last_recipe_ids.copy()
        result = run_turn(state, store, user_text=text)
        assert result.status != "error"
    assert result.status == case["status"]
    assert [x["name"] for x in result.trace["skills"]] == [PATHS[x] for x in case["path"]]
    assert [r["recipe_id"] for r in result.menu] == case["ids"]
    assert case.get("contains", "") in result.raw
    if case.get("edit"):
        proposal = result.adaptation
        assert [proposal[k] for k in ("source_id", "removed", "added", "changed_steps")] == case["edit"]
        assert old == state.last_recipe_ids
        assert result.evidence[0]["step_ids"] == proposal["changed_steps"]
        assert result.evidence[0]["kind"] == "original_before_edit"
        assert all(proposal["removed"] not in s for s in proposal["steps"] + proposal["ingredients"])
    else:
        assert result.adaptation is None
    if result.menu:
        assert [r["recipe_id"] for r in result.evidence] == case["ids"]
    if result.status != "ok":
        assert not result.menu and not result.adaptation and not result.evidence


def test_registry_validate_and_lazy_loading(monkeypatch, store):
    assert len(CASES) == len({c["id"] for c in CASES}) == 30
    assert set(skills.SPECS) == set(PATHS.values())
    specs = deepcopy(skills.SPECS)
    specs["recipe-search"]["requires"] = ["meal-planning"]
    with pytest.raises(ValueError, match="dependency"):
        skills.validate(specs)
    specs["recipe-search"]["intents"].append("menu")
    with pytest.raises(ValueError, match="duplicate"):
        skills.validate(specs)
    read = []
    load = skills.instructions
    monkeypatch.setattr(skills, "instructions", lambda key: read.append(key) or load(key))
    run_turn(DialogueState(), store, user_text="/memory")
    assert not read
    run_turn(DialogueState(), store, user_text="红烧鸡翅怎么做")
    assert read == ["recipe-search"]
    run_turn(DialogueState(), store, user_text="有黄瓜，推荐一道菜")
    assert read[1:] == ["meal-planning", "recipe-search"]


def test_permissions_depth_and_unwind(store):
    tools = ToolRuntime(store, Budget())
    with tools.skills.use("menu"):
        with pytest.raises(ToolError, match="denied"):
            tools.lookup([101])
        with pytest.raises(ToolError, match="dependency"), tools.skills.use("adapt"):
            pytest.fail()
        with tools.skills.use("search"):
            with pytest.raises(ToolError, match="depth"), tools.skills.use("menu"):
                pytest.fail()
    assert not tools.events and not tools.skills.stack


def test_solver_against_independent_enumeration():
    rows = [
        dict(recipe_id=i, dish=f"d{i}", ingredients=list(ing))
        for i, ing in enumerate(["甲丁", "甲戊", "乙戊", "丙戊", "乙己"], 1)
    ]
    pantry = list("甲乙丙")

    def utility(group):
        all_foods = set().union(*(r["ingredients"] for r in group))
        return (
            5 * len(all_foods & set(pantry))
            + 2 * len({r["ingredients"][0] for r in group})
            - 2 * len(all_foods - set(pantry))
        )

    with Skills().use("menu") as planner:
        for n in range(1, 5):
            optimum = max(map(utility, combinations(rows, n)))
            for mode in ["exact", "beam", "greedy"]:
                picked, info = planner.solve(rows, pantry, n, mode)
                assert len(picked) == n
                assert info["score"] == utility([r for r, _ in picked]) <= optimum
                if mode == "exact":
                    assert info["score"] == optimum
        assert planner.solve(rows[:1], pantry, 2, "exact")[0] == []
        assert (
            planner.solve(rows, pantry, 2, "beam", width=1)[0]
            == planner.solve(rows, pantry, 2, "greedy")[0]
        )


@pytest.mark.parametrize("method", ["beam", "greedy", "exact"])
def test_locked_dish_and_memory(method, store):
    state = DialogueState()
    for msg in ("我不吃花生", "有黄瓜、番茄和鸡蛋，推荐两道菜，尽量少买"):
        result = run_turn(state, store, user_text=msg, planner=method)
    assert result.trace["plan"]["method"] == method
    assert state.pantry == ["黄瓜", "番茄", "鸡蛋"]
    before = state.last_recipe_ids.copy()
    result = run_turn(state, store, user_text="保留第一道，第二道换一个", planner=method)
    assert result.status == "ok" and len(state.last_recipe_ids) == 2
    assert state.last_recipe_ids[0] == before[0] and state.last_recipe_ids[1] not in before + [101]


def test_untrusted_adaptation_is_not_published(monkeypatch, store):
    with Skills().use("adapt") as module:
        propose = module.propose

        def corrupted(*args):
            data, status, msg = propose(*args)
            data["steps"][0] = "伪造步骤"
            return data, status, msg

        monkeypatch.setattr(module, "propose", corrupted)
    state = DialogueState()
    r = run_turn(state, store, user_text="番茄炒蛋去掉葱")
    assert r.status == "error" and "edit_mismatch" in r.warnings
    assert not r.adaptation and not r.evidence and not state.last_recipe_ids


def test_scope_and_budget(store):
    state = DialogueState()
    r = run_turn(state, store, user_text="番茄炒蛋去掉葱", budget=Budget(max_calls=2))
    assert r.status == "error" and r.adaptation is None and not state.taboos
    assert not run_turn(state, store, user_text="把蒜换成姜").menu
    run_turn(state, store, user_text="取消")
    assert not state.pending_edit
    assert not run_turn(state, store, user_text="蒜香拍黄瓜").adaptation
    store.index_version = "other"
    r = run_turn(state, store, user_text="番茄炒蛋去掉葱")
    assert r.status == "no_solution" and not r.adaptation


def test_dinner_party_uses_actual_inventory_and_does_not_persist_guest(store):
    state = DialogueState()
    text = "今天有两个朋友来家里吃饭，冰箱里有鸡蛋、番茄、牛肉和土豆。我不吃辣，其中一个朋友不吃牛肉，帮我准备三道菜，尽量少买东西。"
    result = run_turn(state, store, user_text=text)
    assert state.pantry == ["鸡蛋", "番茄", "牛肉", "土豆"]
    assert len(result.menu) == 3 and result.trace["plan"]["economy"]
    assert "牛肉" not in result.raw and "牛肉" not in state.anonymous_profile
    assert "辣" in state.anonymous_profile


def test_nonexistent_rule_and_unknown_subject_are_not_silently_applied(store):
    for text in ("把土豆丝里的醋换成牛奶", "把烧鸡里的蒜换成姜"):
        r = run_turn(DialogueState(), store, user_text=text)
        assert r.status == "no_solution" and not r.adaptation


@pytest.mark.parametrize("count", ["七", "十", "12"])
def test_out_of_range_count_is_not_a_partial_menu(store, count):
    state = DialogueState()
    result = run_turn(state, store, user_text=f"有黄瓜和番茄，准备{count}道菜")
    assert result.status == "clarify" and not result.menu and not result.trace["skills"]
