"""Runtime initialization shared by the CLI and integration evaluator."""

from __future__ import annotations

import argparse
import os
from contextlib import contextmanager
from pathlib import Path

from .demo import build_demo_store
from .rag_store import RAGStore


def distinct_paths(*paths) -> bool:
    """Prevent logs/snapshots writing into a database, even via an existing hard link."""
    resolved = [Path(p).resolve() for p in paths if p and str(p) != ":memory:"]
    if len(set(resolved)) != len(resolved):
        return False
    files = [p.stat() for p in resolved if p.exists()]
    return len({(s.st_dev, s.st_ino) for s in files}) == len(files)


def add_runtime_args(parser: argparse.ArgumentParser) -> None:
    from agentic_recipe.RAG.retrieval import METHODS

    parser.add_argument("--agent-model", type=Path, help="本地 MLX 权重目录，启用受限工具决策")
    parser.add_argument("--agent-python", help="已安装 mlx-lm 的解释器")
    parser.add_argument("--agent-timeout", type=float, help="单次模型调用秒数，含排队")
    corpus = parser.add_argument_group("本地下厨房索引")
    corpus.add_argument("--corpus-dir", type=Path, help="默认 outputs/xcf")
    corpus.add_argument("--knowledge-dir", type=Path, help="启用与菜谱版本匹配的只读知识库")
    corpus.add_argument("--retriever", choices=METHODS, help="默认 chinese，向量与重排需安装 retrieval")
    paths = parser.add_argument_group("完整模式（需安装 full 并准备 v3 索引）")
    paths.add_argument("--model-path", "--model_path", type=Path)
    paths.add_argument("--db-path", "--db_path", type=Path)
    paths.add_argument("--faiss-path", "--faiss_path", "--faiss_index_path", type=Path)
    paths.add_argument("--meta-path", "--meta_path", type=Path)
    paths.add_argument("--emb-model", "--emb_model", "--emb_model_name")


def resolve_mode(parser: argparse.ArgumentParser, args: argparse.Namespace, default: str) -> str:
    # Existing invocations with model/index flags still select the full pipeline.
    explicit = any([args.model_path, args.db_path, args.faiss_path, args.meta_path, args.emb_model])
    if (
        getattr(args, "knowledge_dir", None)
        or args.mode == "corpus"
        or getattr(args, "corpus_dir", None)
        or getattr(args, "retriever", None)
    ):
        if explicit or args.mode not in (None, "corpus"):
            parser.error("下厨房索引参数不可与 demo 或外部生成模型参数混用")
        return "corpus"
    if explicit and args.mode not in (None, "full"):
        parser.error("外部模型和索引参数仅适用于 --mode full")
    return args.mode or ("full" if explicit else default)


@contextmanager
def runtime(mode: str, args: argparse.Namespace):
    model = getattr(args, "agent_model", None) or os.getenv("RECIPE_AGENT_MODEL")
    if model and mode == "full":
        raise ValueError("外部 full 模式不能再启用 MLX 决策")
    with _resources(mode, args) as resources:
        if not model:
            yield resources
            return
        from .generator import LocalGenerator

        python = getattr(args, "agent_python", None) or os.getenv("RECIPE_AGENT_PYTHON")
        timeout = getattr(args, "agent_timeout", None)
        with LocalGenerator(
            model, python, timeout if timeout is not None else os.getenv("RECIPE_AGENT_TIMEOUT", "12")
        ) as generator:
            resources[0].generator = generator
            yield resources


@contextmanager
def _resources(mode: str, args: argparse.Namespace):
    if mode == "corpus":
        from ...RAG.retrieval import CorpusStore

        store = CorpusStore(
            args.corpus_dir or Path("outputs/xcf"),
            args.retriever or "chinese",
            knowledge_dir=getattr(args, "knowledge_dir", None),
        )
        try:
            yield store, None, None
        finally:
            store.close()
        return

    if mode == "fts":
        store = build_demo_store()
        try:
            yield store, None, None
        finally:
            store.close()
        return

    if mode != "full":
        raise ValueError(f"未知运行模式 {mode}")
    base = Path("src/agentic_recipe/RAG/rag_out")
    db = args.db_path or base / "rag.db"
    index = args.faiss_path or base / "qv_faiss.index"
    meta = args.meta_path or base / "qv_index_meta.json"
    model_path = args.model_path or Path("Qwen3-0.6B")
    for path in (db, index, meta, model_path):
        if not path.exists():
            raise FileNotFoundError(f"完整模式缺少 {path}，无外部文件时请使用 --mode fts。")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if hasattr(args, "seed"):
        torch.manual_seed(args.seed)
    store = RAGStore(
        db_path=db, faiss_path=index, meta_path=meta, emb_model_name=args.emb_model or "BAAI/bge-m3"
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            device_map="auto",
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        model.eval()
        yield store, tokenizer, model
    finally:
        store.close()
