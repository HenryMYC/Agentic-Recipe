"""Persistence boundaries and memory failure modes beyond the golden dialogues."""

from contextlib import closing
from datetime import date, timedelta
import json
from pathlib import Path

import pytest

from agentic_recipe.evals.cases import SUITES, load_cases, validate_case
from agentic_recipe.evals.cli import main as evaluate
from agentic_recipe.evals.graders import grade_memory
from agentic_recipe.evals.source import EvaluationSource
from agentic_recipe.recipe_agent_v3.main import main
from agentic_recipe.recipe_agent_v3.recipe_agent.harness import run_turn
from agentic_recipe.recipe_agent_v3.recipe_agent.memory_store import MemoryStore, ProfileConflict
from agentic_recipe.recipe_agent_v3.recipe_agent.state import DialogueState


@pytest.fixture
def memory(tmp_path):
    with closing(MemoryStore(tmp_path / "profile.sqlite3")) as db:
        yield db.user("alice")


def ask(store, user, text, state=None, **kw):
    return run_turn(state or DialogueState(), store, user_text=text, user_memory=user, **kw)


def test_sqlite_reopen_only_persists_explicit_profile(tmp_path, store):
    path = tmp_path / "p.sqlite3"
    with closing(MemoryStore(path)) as db:
        result = ask(store, db.user("alice"), "我有黄瓜，我对花生过敏，我喜欢蒜，朋友不吃蒜")
        text = json.dumps(result.trace, ensure_ascii=False)
        assert not any(x in text for x in ("alice", "黄瓜", "花生", "蒜", "朋友"))
        raw = db.db.execute("select document from profiles").fetchone()[0]
        assert "朋友" not in raw and "黄瓜" not in raw and "我对" not in raw
    with closing(MemoryStore(path)) as db:
        user = db.user("alice")
        assert ask(store, user, "推荐一道菜").status == "clarify"
        assert ask(store, user, "我有黄瓜，推荐一道菜").menu[0]["recipe_id"] == 102
        assert ask(store, user, "花生拌黄瓜怎么做").status == "no_solution"


def test_optimistic_write_prevents_lost_updates_and_stale_recommendations(
    memory, tmp_path, store, monkeypatch
):
    state = DialogueState()
    with closing(MemoryStore(tmp_path / "profile.sqlite3")) as db:
        other = db.user("alice")
        original = store.search

        def concurrent_update(*args, **kwargs):
            # A second process commits a restriction while selection is still in flight.
            ask(store, other, "不吃花生")
            return original(*args, **kwargs)

        monkeypatch.setattr(store, "search", concurrent_update)
        with pytest.raises(ProfileConflict):
            ask(store, memory, "我有黄瓜，推荐一道菜", state)
        assert state == DialogueState()
    assert memory.read().version == 1
    monkeypatch.setattr(store, "search", original)
    assert ask(store, memory, "我有黄瓜，推荐一道菜", state).menu[0]["recipe_id"] == 102


def test_profile_survives_tool_failure_without_publishing_draft(store, memory):
    state = DialogueState()
    bad = EvaluationSource(store, [], None, ["unavailable", "timeout"])
    result = ask(bad, memory, "我有黄瓜，我对花生过敏，推荐一道菜", state)
    assert result.status == "error" and not state.last_recipe_ids
    assert ask(store, memory, "花生拌黄瓜怎么做").status == "no_solution"


def test_session_snapshot_is_bound_to_owner_and_database(store, memory):
    state = DialogueState()
    ask(store, memory, "不吃葱", state)
    copy = DialogueState.from_json(state.to_json())
    with closing(MemoryStore(":memory:")) as db:
        for user in (None, db.user("alice"), memory.store.user("bob")):
            with pytest.raises(ValueError, match="不匹配"):
                ask(store, user, "查看我的记忆", copy)
    assert ask(store, memory, "番茄炒蛋怎么做", copy).menu[0]["recipe_id"] == 106


def test_legacy_snapshot_does_not_silently_seed_new_account(store, memory):
    state = DialogueState.from_json({"taboos": ["花生"]})
    assert ask(store, memory, "花生拌黄瓜怎么做", state).status == "no_solution"
    assert not memory.read().facts


def test_expired_override_on_existing_menu_stops_step_lookup(store, memory):
    state = DialogueState()
    day = date(2026, 12, 31)
    ask(store, memory, "不吃葱", state, day=day)
    ask(store, memory, "今天可以吃葱", state, day=day)
    assert ask(store, memory, "番茄炒蛋怎么做", state, day=day).menu[0]["recipe_id"] == 105
    answer = ask(store, memory, "第几步放盐？", state, day=day + timedelta(days=1))
    assert answer.status == "clarify" and state.invalid_recipe_ids == [105]
    assert not answer.evidence and "expire" in answer.trace["memory"]["actions"]


def test_profile_cannot_be_overridden_by_guest_or_wrong_confirmation(store, memory):
    state = DialogueState()
    for msg in ["我对花生过敏", "现在可以吃花生了", "我有黄瓜", "确认更正花生过敏记录"]:
        ask(store, memory, msg, state)
    assert state.taboos == ["花生"]
    assert not state.pending_memory and not state.last_recipe_ids


def test_allergy_beats_approved_category_exception(store, memory):
    state = DialogueState()
    for msg in ["不吃海鲜", "可以吃虾了", "确认本餐允许虾"]:
        ask(store, memory, msg, state)
    assert ask(store, memory, "西兰花炒虾仁怎么做", state).menu
    ask(store, memory, "我对虾过敏")
    assert not ask(store, memory, "西兰花炒虾仁怎么做", state).menu
    assert state.invalid_recipe_ids == [117]


def test_soft_feedback_is_scoped_to_index_version_and_bounded(store, memory):
    state = DialogueState()
    ask(store, memory, "姜醋黄瓜怎么做", state)
    for _ in range(51):
        ask(store, memory, "接受这道菜", state)
    assert len(memory.read().feedback) == 50
    assert ask(store, memory, "我有黄瓜，推荐一道菜").menu[0]["recipe_id"] == 103
    store.index_version = "other"
    assert ask(store, memory, "我有黄瓜，推荐一道菜").menu[0]["recipe_id"] == 101


def test_cli_cross_process_contract(tmp_path, capsys):
    db = str(tmp_path / "a.db")
    args = ["--memory-db", db, "--user-id", "a", "--json"]
    assert main([*args, "-q", "我对花生过敏", "-q", "/reset"]) == 0
    capsys.readouterr()
    assert main([*args, "-q", "花生拌黄瓜怎么做"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "no_solution"
    for invalid in (
        ["--memory-db", db],
        ["--user-id", "u"],
        [*args, "--demo"],
        [*args, "--trace-file", db],
    ):
        with pytest.raises(SystemExit) as ex:
            main(invalid)
        assert ex.value.code == 2


def test_memory_suite_validates_and_replays(tmp_path):
    spec = load_cases(SUITES["memory"])
    assert len(spec["cases"]) == 75
    report = tmp_path / "report.json"
    tape = tmp_path / "tape.json"
    args = ["--suite", "memory", "--report", str(report)]
    for option in ["--record-candidates", "--replay-candidates"]:
        assert evaluate([*args, option, str(tape)]) == 0
        result = json.loads(report.read_text(encoding="utf-8"))
        assert result["summary"]["passed_turns"] == 203
        assert (result["summary"]["fts_calls"] == 0) == (option == "--replay-candidates")
        assert "memory_owner" not in report.read_text(encoding="utf-8")
    errors = list(grade_memory({"allergy": ["花生"], "version": 2}, {"allergy": [], "version": 1}))
    assert {issue.check for issue in errors} == {"allergy", "version"}


def test_incomplete_memory_case_is_rejected():
    sample = json.loads(Path(SUITES["memory"]).read_text(encoding="utf-8").splitlines()[0])
    sample["turns"][0]["day"] = 1
    sample["turns"][1]["day"] = 0
    with pytest.raises(ValueError, match="日期"):
        validate_case(sample)
    del sample["turns"][0]["actor"]
    with pytest.raises(ValueError, match="actor"):
        validate_case(sample)


def test_target_day_survives_slot_collection_without_expiring_today(store, memory):
    day = date(2026, 12, 31)
    state = DialogueState()
    ask(store, memory, "今天不吃鸡蛋", state, day=day)
    assert ask(store, memory, "明天帮我推荐一道菜", state, day=day).status == "clarify"
    state = DialogueState.from_json(state.to_json())
    assert ask(store, memory, "我有番茄", state, day=day).menu
    assert state.menu_date == "2027-01-01"
    assert ask(store, memory, "今天番茄炒蛋怎么做", state, day=day).status == "no_solution"
    assert ask(store, memory, "番茄炒蛋怎么做", day=day + timedelta(days=1)).menu


def test_scheduled_restriction_is_not_active_early(store, memory):
    day = date(2026, 12, 31)
    ask(store, memory, "明天不吃葱", day=day)
    assert ask(store, memory, "今天番茄炒蛋怎么做", day=day).menu[0]["recipe_id"] == 105
    assert ask(store, memory, "明天番茄炒蛋怎么做", day=day).menu[0]["recipe_id"] == 106
    assert ask(store, memory, "番茄炒蛋怎么做", day=day + timedelta(days=1)).menu[0]["recipe_id"] == 106
    assert ask(store, memory, "番茄炒蛋怎么做", day=day + timedelta(days=2)).menu[0]["recipe_id"] == 105


def test_questions_do_not_mutate_profile_or_confirm_deletion(store, memory):
    state = DialogueState()
    for msg in ("我不吃蒜", "我可以吃蒜？", "我对花生过敏吗？", "/forget", "确认清空个人记忆？"):
        ask(store, memory, msg, state)
    assert state.taboos == ["蒜"] and memory.read().version == 1
    assert ask(store, memory, "确认清空个人记忆", state).status == "clarify"


def test_stale_memory_confirmation_cannot_erase_new_restriction(store, memory):
    state = DialogueState()
    ask(store, memory, "不吃花生", state)
    ask(store, memory, "/forget", state)
    ask(store, memory, "不吃蒜")
    result = ask(store, memory, "确认清空个人记忆", state)
    assert result.status == "clarify" and set(state.taboos) == {"花生", "蒜"}
    assert not state.pending_memory and memory.read().version == 2


def test_day_restriction_does_not_cancel_another_days_exception(store, memory):
    today = date(2026, 9, 1)
    for msg in ("我不吃蒜", "我今天可以吃蒜", "明天不吃蒜"):
        ask(store, memory, msg, day=today)
    assert ask(store, memory, "今天蒜香拍黄瓜怎么做", day=today).menu
    assert ask(store, memory, "明天蒜香拍黄瓜怎么做", day=today).status == "no_solution"
    ask(store, memory, "我明天可以吃蒜", day=today)
    assert ask(store, memory, "明天蒜香拍黄瓜怎么做", day=today).menu
    assert ask(store, memory, "蒜香拍黄瓜怎么做", day=today + timedelta(days=2)).status == "no_solution"


def test_meal_override_preserves_day_record_in_other_sessions(store, memory):
    state = DialogueState()
    ask(store, memory, "今天不要葱", state)
    ask(store, memory, "这顿可以吃葱", state)
    assert ask(store, memory, "番茄炒蛋怎么做", state).menu[0]["recipe_id"] == 105
    assert ask(store, memory, "番茄炒蛋怎么做").menu[0]["recipe_id"] == 106
    ask(store, memory, "这顿不吃葱", state)
    assert ask(store, memory, "今天可以吃葱", state).status == "clarify"
    assert ask(store, memory, "番茄炒蛋怎么做", state).menu[0]["recipe_id"] == 106


def test_undo_uses_the_meal_date_and_preserves_blocked_history(store, memory):
    st = DialogueState()
    today = date(2026, 12, 31)
    for text in ("明天番茄炒蛋怎么做", "换一个", "明天不吃葱"):
        ask(store, memory, text, st, day=today)
    assert st.last_recipe_ids == [106] and st.history[-1]["last_recipe_ids"] == [105]
    st = DialogueState.from_json(st.to_json())
    result = ask(store, memory, "撤销", st, day=today)
    assert result.status == "clarify" and not result.evidence and "葱" in result.raw
    assert st.last_recipe_ids == [106] and st.menu_date == "2027-01-01" and st.history
    result = ask(store, memory, "撤销", st, day=date(2027, 1, 2))
    assert result.status == "ok" and st.last_recipe_ids == [105]
    assert not st.history and st.menu_date == "2027-01-02"


def test_ordinal_howto_checks_the_active_menu_not_the_request_day(store, memory):
    st = DialogueState()
    today = date(2026, 12, 17)
    ask(store, memory, "明天番茄炒蛋怎么做", st, day=today)
    ask(store, memory, "明天不吃葱", day=today)
    result = ask(store, memory, "第一道怎么做", st, day=today)
    assert result.status == "clarify" and not result.evidence and st.invalid_recipe_ids == [105]
    assert ask(store, memory, "今天番茄炒蛋怎么做", st, day=today).status == "ok"
    assert st.menu_date == today.isoformat()


@pytest.mark.parametrize(
    "message, category",
    [
        ("我不吃花生，鸡蛋", "avoid"),
        ("我对花生, 鸡蛋过敏", "allergy"),
        ("我不吃花生, 鸡蛋、牛奶", "avoid"),
    ],
)
def test_food_list_does_not_drop_restrictions_or_fill_inventory(message, category, store, memory):
    st = DialogueState()
    ask(store, memory, "推荐一道菜", st)
    ask(store, memory, message, st)
    assert not st.pantry and "pantry" in st.pending_slots
    expected = {"花生", "鸡蛋"} | ({"牛奶"} if "牛奶" in message else set())
    assert {f.entity for f in memory.read().facts if f.category == category} == expected
    assert ask(store, memory, "番茄炒蛋怎么做").status == "no_solution"


def test_comma_ends_list_before_new_clause(store, memory):
    st = DialogueState()
    result = ask(store, memory, "我不吃花生，番茄炒蛋怎么做", st)
    assert result.menu and st.taboos == ["花生"]
    ask(store, memory, "朋友不吃牛奶, 鸡蛋，家里有黄瓜", st)
    assert set(st.taboos) == {"花生", "牛奶", "鸡蛋"} and st.pantry == ["黄瓜"]
    assert [f.entity for f in memory.read().facts] == ["花生"]
