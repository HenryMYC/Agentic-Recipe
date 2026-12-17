"""Exercise the product boundary with no model download, plus an isolated worker stub."""

import asyncio
from contextlib import closing
import json
import os
import sys
from threading import Event

from fastapi import HTTPException
import httpx
import pytest

from agentic_recipe.recipe_agent_v3.recipe_agent import api, generator, sessions
from agentic_recipe.recipe_agent_v3.recipe_agent.demo import build_demo_store
from agentic_recipe.recipe_agent_v3.recipe_agent.harness import run_turn, DialogueState
from agentic_recipe.recipe_agent_v3.recipe_agent.telemetry import rates, summarize


class Script:
    def __init__(self, *values):
        self.values = iter(values)
        self.history = []

    def generate(self, prompt, options):
        self.history.append((prompt, options))
        value = next(self.values)
        if isinstance(value, Exception):
            raise value
        return dict(
            text=options[value] if isinstance(value, int) else value, input_tokens=7, output_tokens=2
        )


@pytest.fixture
def demo():
    with closing(build_demo_store()) as store:
        yield store


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def app_client(monkeypatch):
    for key in list(os.environ):
        if key.startswith("RECIPE_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("RECIPE_MODE", "fts")
    app = api.create_app()
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield app, client


def test_model_controls_implicit_route_and_constrained_menu(demo):
    st = DialogueState()
    assert run_turn(st, demo, user_text="想学番茄炒蛋").status == "clarify"
    demo.generator = Script(0, 1, -1)
    r = run_turn(st, demo, user_text="想学番茄炒蛋")
    assert r.menu[0]["recipe_id"] == 105
    result = run_turn(st, demo, user_text="我有土豆和牛肉，推荐两道菜")
    assert result.status == "ok"
    choices = demo.generator.history[-1][1]
    assert len(choices) > 1
    assert (
        [x["recipe_id"] for x in result.evidence]
        == json.loads(choices[-1])["arguments"]["ids"]
        == [109, 115]
    )
    assert result.trace["tools"][-2]["ids"] == [109, 115]
    assert result.trace["model"] == dict(calls=2, input_tokens=14, output_tokens=4)
    assert [d["stage"] for d in result.trace["decisions"]] == ["route", "select"]
    trace = summarize(result.trace, 1, (1, 2))
    assert trace["estimated_usd"] == 0.000022
    assert "牛肉" not in json.dumps(trace, ensure_ascii=False)
    assert "ids" not in trace["tools"][0]


@pytest.mark.parametrize(
    "bad",
    [
        '{"name":"get_recipe","arguments":{"ids":[109,999]}}',
        '{"name":"get_recipe","arguments":{"ids":[true,114]}}',
        '{"name":"get_recipe","arguments":{"ids":[109,114],"extra":0}}',
        '{"name":"delete","name":"get_recipe","arguments":{"ids":[109,114]}}',
        '{"name":"get_recipe","arguments":{"ids":[109,114]}} trailing',
    ],
)
def test_bad_arguments_cannot_reach_tool(demo, bad):
    demo.generator = Script(1, bad, bad)
    r = run_turn(DialogueState(), demo, user_text="我有土豆和牛肉，推荐两道菜")
    assert r.warnings == ["generator_invalid_action"]
    assert [e["recipe_id"] for e in r.evidence] == [109, 114]
    assert r.trace["model"]["calls"] == 3
    assert not any(999 in t.get("ids", []) for t in r.trace["tools"])


def test_only_protocol_failure_retries(demo):
    demo.generator = Script("not-json", 0)
    result = run_turn(DialogueState(), demo, user_text="番茄炒蛋怎么做")
    assert not result.warnings and result.trace["model"]["input_tokens"] == 14
    assert [r["outcome"] for r in result.trace["decisions"]] == ["invalid_action", "ok"]
    for error, reason in [(TimeoutError(), "timeout"), (RuntimeError("secret"), "unavailable")]:
        demo.generator = Script(error)
        result = run_turn(DialogueState(), demo, user_text="我有土豆和牛肉，推荐两道菜")
        assert result.status == "ok" and result.warnings == ["generator_" + reason]
        assert result.trace["model"]["calls"] == 1
        trace = summarize(result.trace, 0, (1, 1))
        assert trace["estimated_usd"] is None and not trace["usage_complete"]
        assert "secret" not in str(result.trace)


def test_explicit_constraints_memory_undo_and_adapt(demo):
    demo.generator = Script(1, 0)
    state = DialogueState()
    assert run_turn(state, demo, user_text="我对葱过敏").status == "ok"
    result = run_turn(state, demo, user_text="番茄炒蛋怎么做")
    assert result.menu[0]["recipe_id"] == 106
    assert result.warnings == ["generator_intent_conflict"]
    proposal = run_turn(state, demo, user_text="蒜香拍黄瓜，把蒜换成姜")
    assert proposal.adaptation["source_id"] == 102
    assert run_turn(state, demo, user_text="第一道第1步").evidence[0]["recipe_id"] == 106
    assert run_turn(state, demo, user_text="撤销").menu == []
    assert len(demo.generator.history) == 2 and state.taboos == ["葱"]


def test_session_capacity_expiration_and_reset_waiter(monkeypatch):
    clock = [1.0]
    monkeypatch.setattr(sessions, "monotonic", lambda: clock[0])
    reg = sessions.Sessions(1, 10)
    with reg.acquire("a") as slot:
        slot.session = sessions.Session()
        clock[0] += 11
        assert reg.count() == 1
        with pytest.raises(HTTPException, match="capacity"):
            with reg.acquire("b"):
                pass
    assert reg.count() == 1
    clock[0] += 11
    assert reg.count() == 0
    with reg.acquire("new"):
        pass
    assert not reg.entries


@pytest.mark.skipif(sys.platform == "win32", reason="MLX uses POSIX pipes")
def test_worker_timeout_restarts_and_strips_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("RECIPE_USER_TOKENS", "private")
    (tmp_path / "config.json").write_text("{}")
    worker = tmp_path / "mlx_worker.py"
    worker.write_text("""
import sys,os,time,json
assert "RECIPE_USER_TOKENS" not in os.environ
print('{"ready":true}',flush=True)
for line in sys.stdin:
    if json.loads(line)["prompt"]=="stop":
        time.sleep(30)
    print('{"text":"ok"}',flush=True)
""")
    monkeypatch.setattr(generator, "__file__", str(tmp_path / "generator.py"))
    with generator.LocalGenerator(tmp_path, sys.executable, 0.1) as g:
        with pytest.raises(TimeoutError):
            g.generate("stop", [])
        assert g.process is None
        g.timeout = 3
        assert g.generate("next", []) == {"text": "ok"}
    assert g.process is None


@pytest.mark.parametrize("bad", ["-1", "nan", "inf", "wrong"])
def test_invalid_price_fails_fast(monkeypatch, bad):
    monkeypatch.setenv("RECIPE_INPUT_USD_PER_MILLION", bad)
    monkeypatch.setenv("RECIPE_OUTPUT_USD_PER_MILLION", "1.5")
    with pytest.raises(ValueError):
        rates()


@pytest.mark.anyio
async def test_web_and_cited_sources_only(app_client):
    app, client = app_client
    root = await client.get("/")
    assert "知味厨房" in root.text and "frame-ancestors" in root.headers["Content-Security-Policy"]
    for path in ("kitchen.js", "kitchen.css", "kitchen.png"):
        assert (await client.get("/" + path)).status_code == 200
    assert (await client.get("/capabilities")).json()["engine"] == "rules"
    session = dict(session_id="s")
    assert not (await client.post("/profile", json=session)).json()["facts"]
    assert (await client.get("/health")).json()["sessions"] == 0
    r = await client.post("/chat", json=dict(**session, text="我不吃葱，番茄炒蛋怎么做"))
    assert r.headers["cache-control"] == "no-store"
    chat = r.json()
    assert chat["context"]["taboos"] == ["葱"] and chat["trace"]["tool_successes"] == 3
    assert "番茄" not in str(chat["trace"])
    req = dict(**session, trace_id=chat["trace_id"], recipe_id=106)
    evidence = (await client.post("/evidence", json=req)).json()
    assert evidence["steps"] == json.loads(chat["raw"])["dishes"][0]["steps"]
    for invalid in (dict(recipe_id=105), dict(trace_id="fake"), dict(session_id="other")):
        assert (await client.post("/evidence", json=req | invalid)).status_code == 404
    assert (await client.post("/evidence", json=req | dict(recipe_id=True))).status_code == 422
    await client.post("/chat", json=dict(**session, text="我不吃鸡蛋"))
    assert (await client.post("/evidence", json=req)).status_code == 409
    await client.post("/reset", json=session)
    assert (await client.post("/evidence", json=req)).status_code == 404


@pytest.mark.anyio
async def test_user_profile_and_cross_session_revocation(monkeypatch, tmp_path):
    monkeypatch.setenv("RECIPE_MEMORY_DB", str(tmp_path / "memory.db"))
    monkeypatch.setenv("RECIPE_MODE", "fts")
    tokens = {"alice": "a" * 32, "bob": "b" * 32}
    monkeypatch.setenv("RECIPE_USER_TOKENS", json.dumps(tokens))

    def headers(name):
        return {"Authorization": "Bearer " + tokens[name]}

    app = api.create_app()
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            session = dict(session_id="s")
            a, b = headers("alice"), headers("bob")
            req = dict(**session, text="番茄炒蛋怎么做")
            r = (await c.post("/chat", json=req, headers=a)).json()
            ref = dict(**session, trace_id=r["trace_id"], recipe_id=105)
            assert (await c.post("/evidence", json=ref, headers=b)).status_code == 404
            assert (await c.post("/profile", json=session)).status_code == 401
            await c.post("/chat", json=dict(session_id="another", text="我对鸡蛋过敏"), headers=a)
            assert (await c.post("/evidence", json=ref, headers=a)).status_code == 409
            assert (await c.post("/profile", json=session, headers=a)).json()["facts"][0][
                "entity"
            ] == "鸡蛋"
            assert (await c.post("/profile", json=session, headers=b)).json()["facts"] == []


@pytest.mark.anyio
async def test_different_session_progresses_but_reset_waits(app_client, monkeypatch):
    app, client = app_client
    real = api.run_turn
    entered, release = Event(), Event()

    def blocked(*args, **kwargs):
        if kwargs["user_text"] == "番茄炒蛋怎么做":
            entered.set()
            assert release.wait(5)
        return real(*args, **kwargs)

    monkeypatch.setattr(api, "run_turn", blocked)
    pending = asyncio.create_task(client.post("/chat", json=dict(session_id="s", text="番茄炒蛋怎么做")))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        reset = asyncio.create_task(client.post("/reset", json=dict(session_id="s")))
        fast = await asyncio.wait_for(
            client.post("/chat", json=dict(session_id="t", text="土豆丝怎么做")), 2
        )
        assert fast.json()["status"] == "ok" and not reset.done()
        assert (await client.get("/health")).status_code == 200
    finally:
        release.set()
    assert (await pending).status_code == 200
    assert (await reset).json()["ok"]
    assert (await client.get("/health")).json()["sessions"] == 1


@pytest.mark.anyio
async def test_http_telemetry_replay_and_4xx_never_log_text(tmp_path, monkeypatch):
    from scripts.trace_summary import summarize as aggregate

    path = tmp_path / "private" / "redacted.jsonl"
    monkeypatch.setenv("RECIPE_MODE", "fts")
    monkeypatch.setenv("RECIPE_TRACE_FILE", str(path))
    monkeypatch.setenv("RECIPE_INPUT_USD_PER_MILLION", "1")
    monkeypatch.setenv("RECIPE_OUTPUT_USD_PER_MILLION", "2")
    app = api.create_app()
    async with app.router.lifespan_context(app):
        app.state.resources[0].generator = Script(0)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            payload = dict(session_id="private-id", request_id="my-key", text="我不吃葱，番茄炒蛋怎么做")
            for _ in range(2):
                response = await client.post("/chat", json=payload)
                assert response.status_code == 200
            assert (await client.post("/chat", json=payload | dict(text="another"))).status_code == 409
    raw = path.read_text()
    assert not any(x in raw for x in ("private-id", "my-key", "another", "番茄", "葱"))
    rows = list(map(json.loads, raw.splitlines()))
    assert rows[0]["trace_id"] == rows[1]["trace_id"] and rows[1]["replay"]
    report = aggregate(rows)
    assert report["calls"] == 1 and report["replays"] == 1 and report["turns"] == 1
    assert report["causes"] == {"http_409": 1} and report["input_tokens"] == 7
    assert report["estimated_usd_per_ok_turn"] == 0.000011
