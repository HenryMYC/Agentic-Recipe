"""Exercise an installed CLI and HTTP app with identical requests and a fresh session."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import asyncio
import httpx

from agentic_recipe.recipe_agent_v3.recipe_agent.api import create_app


async def replay(corpus, model, python):
    for key in list(os.environ):
        if key.startswith("RECIPE_"):
            os.environ.pop(key)
    mode = "corpus" if corpus else "fts"
    os.environ["RECIPE_MODE"] = mode
    args = [sys.executable, "-m", "agentic_recipe", "--mode", mode, "--json"]
    if corpus:
        args.extend(["--corpus-dir", "outputs/xcf", "--knowledge-dir", "outputs/knowledge"])
        os.environ.update(RECIPE_CORPUS_DIR="outputs/xcf", RECIPE_KNOWLEDGE_DIR="outputs/knowledge")
    if model:
        os.environ.update(RECIPE_AGENT_MODEL=model, RECIPE_AGENT_PYTHON=python)
    texts = [
        "推荐两道菜",
        "土豆、牛肉",
        "第二道换一个",
        "撤销",
        "第二道第1步",
        "凉拌黄瓜，把香醋换成米醋" if corpus else "蒜香拍黄瓜，把蒜换成姜",
        "番茄炒蛋怎么做，我不吃鸡蛋",
    ]
    expected = ["clarify", "ok", "ok", "ok", "ok", "ok", "no_solution"]
    for text in texts:
        args.extend(["-q", text])
    replies = subprocess.check_output(args, text=True)
    cli = list(map(json.loads, replies.splitlines()))
    rows = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "events.jsonl"
        os.environ["RECIPE_TRACE_FILE"] = str(path)
        app = create_app()
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
        ):
            caps = (await client.get("/capabilities")).json()
            for i, (text, status, command) in enumerate(zip(texts, expected, cli, strict=True)):
                payload = dict(session_id="integration", expected_version=i, text=text, request_id=f"r{i}")
                r = (await client.post("/chat", json=payload)).raise_for_status().json()
                for field in ("status", "menu", "evidence", "state_version", "adaptation", "warnings"):
                    if command[field] != r[field]:
                        raise ValueError(f"CLI / HTTP drift on {i + 1} {field}")
                if r["status"] != status:
                    raise ValueError("unexpected task outcome")
                if r["menu"] and json.loads(r["raw"])["dishes"] != command["dishes"]:
                    raise ValueError("different recipes")
                if not r["menu"] and r["raw"] != command["reply"]:
                    raise ValueError("different reply")
                if i == 2 and (await client.post("/chat", json=payload)).json() != r:
                    raise ValueError("repeated swap")
                for evidence in r["evidence"]:
                    source = (
                        (
                            await client.post(
                                "/evidence",
                                json=dict(
                                    session_id=payload["session_id"],
                                    trace_id=r["trace_id"],
                                    recipe_id=evidence["recipe_id"],
                                ),
                            )
                        )
                        .raise_for_status()
                        .json()
                    )
                    if source["step_ids"] != evidence["step_ids"] or max(source["step_ids"]) > len(
                        source["steps"]
                    ):
                        raise ValueError("citation mismatch")
                rows.append(
                    dict(
                        request=text,
                        version=r["state_version"],
                        status=status,
                        intent=r["trace"]["intent"],
                        evidence=r["evidence"],
                        warnings=r["warnings"],
                        decisions=r["trace"]["decisions"],
                        tools=r["trace"]["tools"],
                    )
                )
        events = list(map(json.loads, path.read_text().splitlines()))
        if sum(x["replay"] for x in events) != 1 or len(events) != 16:
            raise ValueError("missing HTTP operations")
    if model and not any(r["decisions"] for r in rows):
        raise ValueError("missing model")
    if rows[1]["evidence"] != rows[3]["evidence"] or rows[1]["evidence"] == rows[2]["evidence"]:
        raise ValueError("swap/undo failed")
    return dict(capabilities=caps, turns=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", action="store_true")
    p.add_argument("--model")
    p.add_argument("--python", default="outputs/phase3/llm/bin/python")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = asyncio.run(replay(args.corpus, args.model, args.python))
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("CLI and HTTP agree on all 7 turns, 1 replay and 8 citations")
