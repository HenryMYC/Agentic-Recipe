# -*- coding: utf-8 -*-
"""
CLI entrypoint for the refactored Recipe RAG Agent.

Usage (example):
  python main.py ^
    --model_path "E:/Agentic recipe/Qwen3-0.6B" ^
    --db_path "../RAG/rag_out/rag.db" ^
    --faiss_path "../RAG/rag_out/qv_faiss.index" ^
    --meta_path "../RAG/rag_out/qv_index_meta.json" ^
    --emb_model "BAAI/bge-m3" ^
    --session_file "session_state.json" ^
    --log_file "agent_trace.log"
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from recipe_agent.agent import agent_step
from recipe_agent.llm import LLMConfig
from recipe_agent.rag_store import RAGStore
from recipe_agent.state import DialogueState
# main.py 顶部 import 区域加一行
from recipe_agent.renderer import render_assistant_output


def setup_logging(log_file: Path | None) -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")

    # console
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    root.addHandler(sh)

    # file
    if log_file is not None:
        fh = logging.FileHandler(str(log_file), encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)
        root.addHandler(fh)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default=r"E:\Agentic recipe\Qwen3-0.6B", help="本地 Qwen 模型目录，如 E:/.../Qwen3-0.6B")
    p.add_argument("--db_path", type=str, default=r"E:\Agentic recipe\src\agentic_recipe\RAG\rag_out\rag.db", help="SQLite rag.db 路径")
    p.add_argument("--faiss_path", type=str, default=r"E:\Agentic recipe\src\agentic_recipe\RAG\rag_out\qv_faiss.index", help="FAISS index 文件路径")
    p.add_argument("--meta_path", type=str, default=r"E:\Agentic recipe\src\agentic_recipe\RAG\rag_out\qv_index_meta.json", help="meta json 路径（用于存在校验）")
    p.add_argument("--emb_model", type=str, default="BAAI/bge-m3", help="SentenceTransformer embedding model")
    p.add_argument("--session_file", type=str, default="", help="可选：会话状态文件（保存/恢复）")
    p.add_argument("--log_file", type=str, default="agent_trace5.log", help="日志文件路径")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    log_path = Path(args.log_file).resolve() if args.log_file else None
    setup_logging(log_path)

    db_path = Path(args.db_path).resolve()
    faiss_path = Path(args.faiss_path).resolve()
    meta_path = Path(args.meta_path).resolve()

    if not db_path.exists():
        raise FileNotFoundError(f"找不到 SQLite DB：{db_path}")
    if not faiss_path.exists():
        raise FileNotFoundError(f"找不到 FAISS index：{faiss_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"找不到 meta：{meta_path}")

    print("✅ RAGStore 初始化中 ...")
    store = RAGStore(db_path=db_path, faiss_path=faiss_path, meta_path=meta_path, emb_model_name=args.emb_model)

    print("✅ 加载 tokenizer/model ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    model.eval()

    # optional session persistence
    session_path = Path(args.session_file).resolve() if args.session_file else None
    state = DialogueState.load(session_path) if session_path else DialogueState()

    llm_cfg = LLMConfig()

    print("\n✅ Recipe RAG Agent 已启动。输入你的问题（输入 exit/quit 退出）。\n")
    try:
        while True:
            user_text = input("User> ").strip()
            resp = agent_step(state, store, tokenizer, model, user_text=user_text, llm_cfg=llm_cfg)

            if resp == "__EXIT__":
                print("Bye.")
                break
            
            #渲染器
            pretty = render_assistant_output(resp)
            print("\nAssistant>\n" + pretty + "\n")

            # 输出原始json
            # print("\nAssistant>\n" + resp + "\n") 

            if session_path:
                state.save(session_path)
    finally:
        try:
            store.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
