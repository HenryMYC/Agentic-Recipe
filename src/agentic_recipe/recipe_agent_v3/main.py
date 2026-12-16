"""CLI for a lightweight SQLite demo or an existing v3 model and index."""

from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
import json
import logging
from pathlib import Path
import sqlite3
import sys

if not __package__:  # Preserve python src/agentic_recipe/recipe_agent_v3/main.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agentic_recipe.recipe_agent_v3.recipe_agent.memory_store import MemoryStore
from agentic_recipe.recipe_agent_v3.recipe_agent.harness import run_turn
from agentic_recipe.recipe_agent_v3.recipe_agent.renderer import render, try_parse_agent_json
from agentic_recipe.recipe_agent_v3.recipe_agent.runtime import add_runtime_args, resolve_mode, runtime
from agentic_recipe.recipe_agent_v3.recipe_agent.state import DialogueState


DEMO_TURNS = (
    "推荐一道菜",
    "家里有黄瓜，我不吃花生",
    "换一个，也不要蒜",
    "我不吃葱，番茄炒蛋怎么做？",
    "我不吃鸡蛋，番茄炒蛋怎么做？",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="中文菜谱多轮助手，默认使用内置 SQLite FTS5 示例库。")
    parser.add_argument("--mode", choices=("fts", "full", "corpus"))
    from agentic_recipe.recipe_agent_v3.recipe_agent.skills import PLANNERS

    parser.add_argument("--planner", choices=PLANNERS, default="auto", help="菜单组合策略")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--demo", action="store_true", help="自动运行五轮示例")
    group.add_argument("-q", "--query", action="append", help="可重复指定，按顺序在同一会话中执行")
    parser.add_argument("--json", action="store_true", help="每轮输出一行 JSON")
    parser.add_argument("--session-file", "--session_file", type=Path)
    parser.add_argument("--user-id", help="本机个人档案标识，须同时指定 --memory-db")
    parser.add_argument("--memory-db", type=Path, help="可选的个人记忆 SQLite 文件")
    parser.add_argument("--trace-file", type=Path, help="追加脱敏 JSONL 执行记录")
    parser.add_argument("--log-file", "--log_file", type=Path)
    from agentic_recipe.RAG.retrieval import METHODS

    corpus = parser.add_argument_group("本地下厨房索引")
    corpus.add_argument("--corpus-dir", type=Path, help="默认 outputs/xcf")
    corpus.add_argument("--retriever", choices=METHODS, help="默认 chinese，向量与重排需安装 retrieval")
    add_runtime_args(parser)
    args = parser.parse_args(argv)
    mode = resolve_mode(parser, args, "fts")
    if (args.user_id is None) != (args.memory_db is None):
        parser.error("--memory-db 和 --user-id 须同时使用")
    if args.demo and (mode != "fts" or args.session_file or args.memory_db):
        parser.error("--demo 使用独立的内存会话，不能指定外部模型或会话文件。")
    paths = [x.resolve() for x in (args.session_file, args.log_file, args.trace_file, args.memory_db) if x]
    if len(set(paths)) != len(paths):
        parser.error("会话、日志和 Trace 文件须分别保存。")
    if args.log_file:
        logging.basicConfig(filename=args.log_file, encoding="utf-8", level=logging.INFO)
    scripted = DEMO_TURNS if args.demo else args.query
    tty = sys.stdin.isatty() and not args.json
    try:
        db = closing(MemoryStore(args.memory_db)) if args.memory_db else nullcontext()
        with db as profiles, runtime(mode, args) as (store, tokenizer, model):
            user = profiles.user(args.user_id) if profiles else None
            state = DialogueState.load(args.session_file) if args.session_file else DialogueState()
            if state.memory_owner and state.memory_owner != (user.owner if user else "anonymous"):
                raise ValueError("会话快照与当前用户或记忆库不匹配")
            if not args.json and (args.demo or (not scripted and tty)):
                if mode == "corpus":
                    title = f"下厨房 · {store.method}"
                else:
                    title = "SQLite FTS5 · CPU" if mode == "fts" else "FAISS + FTS5 · 模型已加载"
                count = store.conn.execute("SELECT count(*) FROM recipes").fetchone()[0]
                print(f"Agentic Recipe   /   {title}   /   {count} 道菜谱")
                if not scripted:
                    print("试试「推荐一道菜」或「番茄炒蛋怎么做」   /reset 清空会话   exit 退出")

            def inputs():
                if scripted:
                    yield from scripted
                else:
                    while True:
                        try:
                            yield input("\n你 › " if tty else "")
                        except EOFError:
                            break

            for msg in inputs():
                if scripted and not args.json:
                    print(f"\n你 › {msg}")
                if msg.strip() == "/reset":
                    state = DialogueState()
                    raw, fields = "会话已清空。", {"state_version": 0, "status": "ok"}
                else:
                    result = run_turn(
                        state,
                        store,
                        tokenizer,
                        model,
                        user_text=msg,
                        user_memory=user,
                        planner=args.planner,
                    )
                    raw, fields = result.raw, result.fields()
                    if args.trace_file:
                        args.trace_file.parent.mkdir(parents=True, exist_ok=True)
                        with args.trace_file.open("a", encoding="utf-8") as out:
                            print(json.dumps(result.trace, ensure_ascii=False), file=out)
                if raw == "__EXIT__":
                    break
                if args.json:
                    print(
                        json.dumps(
                            {**(try_parse_agent_json(raw) or {"reply": raw}), **fields}, ensure_ascii=False
                        )
                    )
                else:
                    print(render(raw))
                if args.session_file:
                    args.session_file.parent.mkdir(parents=True, exist_ok=True)
                    state.save(args.session_file)
    except (OSError, ImportError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(2, f"无法运行助手：{exc}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
