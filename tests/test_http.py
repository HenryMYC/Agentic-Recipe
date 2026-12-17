import asyncio
from contextlib import asynccontextmanager
from datetime import date
import secrets
import json

from httpx import ASGITransport, AsyncClient
import pytest

from agentic_recipe.recipe_agent_v3.main import main
from agentic_recipe.recipe_agent_v3.recipe_agent.api import create_app


pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(monkeypatch):
    monkeypatch.setenv("RECIPE_MODE", "fts")
    monkeypatch.delenv("RECIPE_MEMORY_DB", raising=False)
    monkeypatch.delenv("RECIPE_USER_TOKENS", raising=False)
    app = create_app()
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
            yield http


async def chat(client, sid, text, **more):
    response = await client.post("/chat", json=dict(session_id=sid, text=text, **more))
    assert response.status_code == 200, response.text
    return response.json()


async def test_http_uses_the_same_turn_contract_as_cli(client, tmp_path, capsys):
    messages = [
        "有黄瓜、番茄和鸡蛋，不吃花生，两个人吃，推荐两道菜",
        "保留第一道，第二道换成番茄豆腐汤，也不要蒜",
        "第二道第几步放盐？",
    ]
    trace = tmp_path / "logs" / "trace.jsonl"
    assert main(["--json", "--trace-file", str(trace), *[arg for t in messages for arg in ("-q", t)]]) == 0
    replies = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    logs = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    sid = None
    for i, (text, cli, log) in enumerate(zip(messages, replies, logs, strict=True), 1):
        http = await chat(client, sid, text)
        sid = http["session_id"]
        assert sid and http["trace_id"] != log["trace_id"] == cli["trace_id"]
        assert cli["state_version"] == i
        for field in ("status", "menu", "evidence", "state_version", "warnings"):
            assert http[field] == cli[field]
        if cli["menu"]:
            assert json.loads(http["raw"])["dishes"] == cli["dishes"]
        else:
            assert http["raw"] == cli["reply"] == http["rendered"]
    assert replies[-1]["evidence"] == [{"recipe_id": 107, "index_version": "demo-v1", "step_ids": [2]}]
    assert "黄瓜" not in trace.read_text(encoding="utf-8")


async def test_simultaneous_duplicate_swap_commits_once(client):
    await chat(client, "alice", "番茄炒蛋怎么做")

    async def repeat(_):
        return await chat(client, "alice", "换一个", request_id="swap-2", expected_version=1)

    requests = await asyncio.gather(*(repeat(i) for i in range(8)))
    assert all(r == requests[0] for r in requests)
    assert requests[0]["menu"][0]["recipe_id"] == 106
    for changes in ({"request_id": "swap-2", "text": "换一批"}, {"expected_version": 1, "text": "换一个"}):
        assert (await client.post("/chat", json={"session_id": "alice", **changes})).status_code == 409
    result = await chat(client, "alice", "第几步放盐？", expected_version=2)
    assert "第2步" in result["raw"] and result["state_version"] == 3


async def test_separate_sessions_reset_and_exit(client):
    assert (await client.get("/health")).json() == {
        "ok": True,
        "sessions": 0,
        "device": "cpu",
        "mode": "fts",
    }
    await chat(client, "a", "我不吃葱")
    await chat(client, "b", "冰箱有黄瓜")
    a = await chat(client, "a", "番茄炒蛋怎么做", request_id="one", render=False)
    b = await chat(client, "b", "番茄炒蛋怎么做", request_id="one")
    assert a["menu"][0]["recipe_id"] == 106 and a["rendered"] is None
    assert b["menu"][0]["recipe_id"] == 105 and b["rendered"]
    assert (await client.get("/health")).json()["sessions"] == 2
    assert (await client.post("/reset", json={"session_id": "a"})).json() == {"ok": True}
    assert (await client.post("/reset", json={"session_id": "a"})).json()["error"] == "unknown_session"
    after = await chat(client, "a", "番茄炒蛋怎么做", request_id="one")
    assert after["state_version"] == 1 and after["menu"][0]["recipe_id"] == 105
    assert (await chat(client, "b", "第几步放盐？"))["state_version"] == 3
    assert "退出" in (await chat(client, "b", "exit"))["raw"]
    assert (await client.get("/health")).json()["sessions"] == 1
    assert (await client.post("/chat", json={"text": "  "})).status_code == 400


async def test_confirm_replacement_is_idempotent_and_bound_to_session(client):
    await chat(client, "a", "有黄瓜、番茄和鸡蛋，不吃花生，推荐两道菜")
    conflict = await chat(client, "a", "保留第一道，第二道换一个，不吃鸡蛋")
    assert conflict["status"] == "clarify"
    assert not (await chat(client, "b", "好的，一起换吧"))["menu"]
    request = dict(request_id="confirm", expected_version=2)
    first = await chat(client, "a", "好的，一起换吧", **request)
    assert len(first["menu"]) == 2
    assert first == await chat(client, "a", "好的，一起换吧", **request)
    assert (await chat(client, "a", "第二道第几步放盐？"))["state_version"] == 4


@asynccontextmanager
async def personal_client():
    app = create_app()
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
            yield http


@pytest.fixture
def accounts(monkeypatch, tmp_path):
    tokens = {name: secrets.token_hex(24) for name in ("a", "b")}
    monkeypatch.setenv("RECIPE_MODE", "fts")
    monkeypatch.setenv("RECIPE_MEMORY_DB", str(tmp_path / "memory.db"))
    monkeypatch.setenv("RECIPE_USER_TOKENS", json.dumps(tokens))
    return {k: {"Authorization": f"Bearer {v}"} for k, v in tokens.items()}


async def test_identity_is_server_bound_across_restart_and_reset(accounts):
    req = dict(session_id="shared", text="我不吃葱", request_id="same")
    async with personal_client() as http:
        assert (await http.post("/chat", json=req)).status_code == 401
        assert (
            await http.post("/reset", json=req, headers={"Authorization": "Bearer unknown"})
        ).status_code == 401
        r = await http.post("/chat", json=req, headers=accounts["a"])
        assert r.json()["memory_version"] == 1
        s = await http.post(
            "/chat", json={**req, "user_id": "a", "text": "番茄炒蛋怎么做"}, headers=accounts["b"]
        )
        assert s.json()["menu"][0]["recipe_id"] == 105
        assert s.json()["trace_id"] != r.json()["trace_id"]
        assert (await http.post("/reset", json=req, headers=accounts["b"])).json()["ok"]
        assert (await http.post("/chat", json=req, headers=accounts["a"])).json() == r.json()
        assert (await http.post("/reset", json=req, headers=accounts["a"])).json()["ok"]
    async with personal_client() as http:
        r = await http.post("/chat", json={**req, "text": "番茄炒蛋怎么做"}, headers=accounts["a"])
        assert r.json()["state_version"] == 1 and r.json()["menu"][0]["recipe_id"] == 106


async def test_cached_response_cannot_undo_new_restrictions_or_revive_erased_profile(accounts):
    async with personal_client() as http:
        http.headers.update(accounts["a"])
        req = dict(session_id="one", text="花生拌黄瓜怎么做", request_id="first")
        assert (await http.post("/chat", json=req)).json()["menu"]
        await chat(http, "two", "我对花生过敏")
        assert (await http.post("/chat", json=req)).status_code == 409
        assert (await chat(http, "one", "花生拌黄瓜怎么做"))["status"] == "no_solution"
        recall = dict(session_id="one", text="/memory", request_id="view")
        assert "花生" in (await http.post("/chat", json=recall)).json()["raw"]
        await chat(http, "two", "/forget")
        await chat(http, "two", "确认清空个人记忆")
        assert (await http.post("/chat", json=recall)).status_code == 409
        assert "花生" not in (await chat(http, "one", "/memory"))["raw"]


async def test_replay_expires_at_day_boundary(accounts, monkeypatch):
    from agentic_recipe.recipe_agent_v3.recipe_agent import api

    async with personal_client() as http:
        http.headers.update(accounts["a"])
        monkeypatch.setattr(api, "local_day", lambda: date(2026, 12, 31))
        await chat(http, "one", "不吃葱")
        await chat(http, "one", "今天可以吃葱")
        req = dict(session_id="one", text="番茄炒蛋怎么做", request_id="ask")
        assert (await http.post("/chat", json=req)).json()["menu"][0]["recipe_id"] == 105
        monkeypatch.setattr(api, "local_day", lambda: date(2027, 1, 1))
        assert (await http.post("/chat", json=req)).status_code == 409
        assert (await chat(http, "one", req["text"]))["menu"][0]["recipe_id"] == 106


async def test_duplicate_feedback_only_updates_profile_once(accounts):
    async with personal_client() as http:
        http.headers.update(accounts["a"])
        await chat(http, "one", "番茄炒蛋怎么做")
        replies = await asyncio.gather(
            *(chat(http, "one", "喜欢这道菜", request_id="feedback") for _ in range(8))
        )
        assert all(r == replies[0] for r in replies)
        assert "反馈 1 条" in (await chat(http, "two", "/memory"))["raw"]


async def test_memory_mode_rejects_misconfiguration(accounts, monkeypatch):
    monkeypatch.delenv("RECIPE_USER_TOKENS")
    with pytest.raises(ValueError, match="令牌"):
        async with personal_client():
            pytest.fail("personal database requires a token mapping")


async def test_planner_idempotency_and_advice_contract(client):
    payload = dict(
        session_id="s", request_id="menu-1", text="有黄瓜、番茄、鸡蛋，推荐两道菜", planner="beam"
    )
    menu = (await client.post("/chat", json=payload)).json()
    assert menu["planning"]["method"] == "beam"
    assert (await client.post("/chat", json={**payload, "planner": "exact"})).status_code == 409
    assert (await client.post("/chat", json={**payload, "planner": "custom"})).status_code == 422
    result = await chat(client, "s", "番茄炒蛋去掉葱")
    assert not result["menu"] and result["adaptation"]["source_id"] == 105
    assert result["evidence"][0]["kind"] == "original_before_edit"
    assert (await chat(client, "s", "第一道第几步放盐"))["evidence"][0]["recipe_id"] == menu["menu"][0][
        "recipe_id"
    ]


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
async def test_memory_and_trace_must_be_distinct(tmp_path, monkeypatch, alias):
    database = tmp_path / "profile.sqlite"
    sink = tmp_path / "trace"
    database.touch()
    if alias == "same":
        sink = database
    elif alias == "symlink":
        sink.symlink_to(database)
    else:
        sink.hardlink_to(database)
    monkeypatch.setenv("RECIPE_MEMORY_DB", str(database))
    monkeypatch.setenv("RECIPE_USER_TOKENS", json.dumps({"alice": secrets.token_hex(20)}))
    monkeypatch.setenv("RECIPE_TRACE_FILE", str(sink))
    app = create_app()
    with pytest.raises(ValueError, match="须分别保存"):
        async with app.router.lifespan_context(app):
            pytest.fail("conflicting outputs were opened")
    assert database.stat().st_size == 0
