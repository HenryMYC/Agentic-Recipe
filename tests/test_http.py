import asyncio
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
