import json
from pathlib import Path
import os
import subprocess
import sys

import pytest

from agentic_recipe.recipe_agent_v3.main import main


def run_cli(cwd, *args, stdin=""):
    src = Path(__file__).resolve().parents[1] / "src"
    return subprocess.run(
        [sys.executable, "-m", "agentic_recipe", *args],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(src), "PYTHONUTF8": "1"},
        text=True,
        encoding="utf-8",
        input=stdin,
        capture_output=True,
        check=True,
    ).stdout


def test_cpu_demo_outside_project(tmp_path):
    rows = run_cli(tmp_path, "--demo", "--json").splitlines()
    assert len(rows) == 5
    data = [json.loads(row) for row in rows]
    assert "食材" in data[0]["reply"]
    assert [t["dishes"][0]["recipe_id"] for t in data[1:4]] == [102, 103, 106]
    assert "忌口" in data[-1]["reply"]
    assert not list(tmp_path.iterdir())


def test_interactive_session_resume_and_reset(tmp_path):
    args = ("--session-file", "nested/session.json")
    reply = run_cli(tmp_path, *args, stdin="推荐一道菜\nexit\n")
    assert "冰箱" in reply
    reply = run_cli(tmp_path, *args, stdin="家里有黄瓜，我不吃花生\n换一个，也不要蒜\n")
    assert "来源 #102" in reply and "来源 #103" in reply
    path = tmp_path / "nested/session.json"
    assert json.loads(path.read_text(encoding="utf-8"))["used_recipe_ids"] == [102, 103]
    run_cli(tmp_path, *args, "-q", "/reset")
    state = json.loads(path.read_text(encoding="utf-8"))
    assert not state["taboos"] and not state["pantry"] and not state["used_recipe_ids"]


def test_light_imports_do_not_require_model_or_dataset(tmp_path):
    src = Path(__file__).resolve().parents[1] / "src"
    check = (
        "import sys; import agentic_recipe.test_sft_json; "
        "from agentic_recipe.recipe_agent_v3.main import main; "
        "assert main(['--demo']) == 0; "
        "assert not {'torch','faiss','transformers','numpy','sentence_transformers'} & set(sys.modules)"
    )
    subprocess.run(
        [sys.executable, "-S", "-c", check],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(src), "PYTHONUTF8": "1"},
        check=True,
    )


@pytest.mark.parametrize(
    "args",
    [
        ["--demo", "--session-file", "anything.json"],
        ["--mode", "fts", "--db_path", "external.db"],
        ["--demo", "-q", "你好"],
        ["--demo", "--agent-model", "absent"],
        ["--mode", "full", "--db_path", "absent.db"],
    ],
)
def test_conflicting_flags_or_missing_assets_exit_cleanly(args, capsys):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert "Traceback" not in capsys.readouterr().err
