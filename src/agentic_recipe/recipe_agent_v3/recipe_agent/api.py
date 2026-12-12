# -*- coding: utf-8 -*-
"""
FastAPI wrapper for Recipe RAG Agent.

Why this file exists:
- JD 里经常要求 flask/fastapi 的工程落地能力
- 把你已经完成的 CLI agent 一键变成可部署服务（单机/单卡最常见）

Run (single worker recommended, because one GPU model instance):

  # If you keep the recommended repo layout, you can run WITHOUT any env vars:
  uvicorn recipe_agent.api:app --host 0.0.0.0 --port 8000 --workers 1

  # Or override paths via env vars (if your local paths are different):
  MODEL_PATH="E:/Agentic recipe/Qwen3-0.6B" \
  DB_PATH=".../rag.db" FAISS_PATH=".../qv_faiss.index" META_PATH=".../qv_index_meta.json" \
  uvicorn recipe_agent.api:app --host 0.0.0.0 --port 8000 --workers 1

Endpoints:
- GET  /health
- POST /chat   { "text": "...", "session_id": "optional" }
- POST /reset  { "session_id": "..." }
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

from .agent import agent_step
from .llm import LLMConfig
from .rag_store import RAGStore
from .state import DialogueState

logger = logging.getLogger("recipe_agent.api")


# ----------------------------
# Request / Response Schemas
# ----------------------------

class ChatRequest(BaseModel):
    text: str = Field(..., description="User message")
    session_id: Optional[str] = Field(None, description="Session id (optional). If empty, server creates one.")
    render: bool = Field(True, description="Whether to return a user-friendly text rendering in 'rendered'.")


class ChatResponse(BaseModel):
    session_id: str
    raw: str
    rendered: Optional[str] = None


class ResetRequest(BaseModel):
    session_id: str


# ----------------------------
# Globals (single process)
# ----------------------------

_STORE: Optional[RAGStore] = None
_TOKENIZER: Any = None
_MODEL: Any = None
_LLM_CFG: Optional[LLMConfig] = None

# Single lock for model generation (GPU + transformers are typically not thread-safe across concurrent requests).
_GEN_LOCK: Optional[asyncio.Lock] = None

# In-memory sessions (simple + interview-friendly). Production: Redis / DB with TTL.
_SESSIONS: Dict[str, DialogueState] = {}


def _project_root() -> Path:
    """Best-effort repo root discovery (so you can hardcode 'defaults' without machine-specific absolute paths)."""
    here = Path(__file__).resolve()
    # common pattern: <root>/Qwen3-0.6B and <root>/src
    for p in [here] + list(here.parents):
        if (p / "Qwen3-0.6B").exists() and (p / "src").exists():
            return p
    # fallback: assume api.py is under <root>/src/agentic_recipe/recipe_agent_v3/recipe_agent/api.py
    for p in here.parents:
        if p.name == "src" and p.parent.exists():
            return p.parent
    return here.parents[-1]


def _first_existing(candidates: list[Path]) -> Path:
    for p in candidates:
        try:
            if p.exists():
                return p.expanduser().resolve()
        except OSError:
            continue
    raise FileNotFoundError("No existing path found among candidates.")


def _env_or_default_path(env_name: str, default: Path) -> Path:
    """Env override (if set) else use default."""
    val = os.getenv(env_name, "").strip()
    if val:
        return Path(val).expanduser().resolve()
    return default.expanduser().resolve()


def _meta_path_candidates(root: Path, rag_dir: Path, raw_path: str) -> list[Path]:
    p = Path(raw_path)
    if p.is_absolute():
        return [p]
    return [rag_dir / p, root / p]


def _default_rag_paths(root: Path) -> dict[str, Path]:
    """Guess RAG artifacts (db/index/meta) from your repo structure."""
    rag_dir = root / "src" / "agentic_recipe" / "RAG"
    rag_out = rag_dir / "rag_out"

    # Meta mapping (id -> row in sqlite / document fields)
    meta_candidates = [rag_out / "qv_index_meta.json"]
    meta_path = _first_existing(meta_candidates)

    db_candidates: list[Path] = []
    faiss_candidates: list[Path] = []
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        meta_db = meta.get("sqlite_db")
        if isinstance(meta_db, str) and meta_db:
            db_candidates.extend(_meta_path_candidates(root, rag_dir, meta_db))
        meta_faiss = meta.get("faiss_index")
        if isinstance(meta_faiss, str) and meta_faiss:
            faiss_candidates.extend(_meta_path_candidates(root, rag_dir, meta_faiss))
    except Exception:
        pass

    # SQLite DB (FTS + meta)
    db_candidates.extend([
        rag_out / "rag_keep.db",
        rag_out / "rag.db",
        rag_out / "recipes.db",
    ])

    # FAISS index
    faiss_candidates.extend([
        rag_out / "qv_faiss_keep.index",
        rag_out / "qv_faiss.index",
        rag_out / "recipes_faiss.index",
    ])

    out: dict[str, Path] = {}
    out["db_path"] = _first_existing(db_candidates)
    out["faiss_path"] = _first_existing(faiss_candidates)
    out["meta_path"] = meta_path
    return out


def _env_path(name: str, default: str = "") -> Path:
    """Backward-compatible strict env var loader."""
    val = os.getenv(name, default)
    if not val:
        raise RuntimeError(f"Missing required env var: {name}")
    return Path(val).expanduser().resolve()



def _render_answer(raw: str) -> str:
    """
    Minimal renderer: if raw is a {"dishes":[...]} JSON, convert it to human-readable text.
    (你已经有更强的 renderer 的话，可以直接替换这里。)
    """
    raw = raw.strip()
    # agent 可能返回纯文本（比如“已记录忌口：xxx”）
    if not raw.startswith("{"):
        return raw

    import json
    try:
        obj = json.loads(raw)
    except Exception:
        return raw

    dishes = obj.get("dishes")
    if not isinstance(dishes, list) or not dishes:
        return raw

    lines = []
    for i, d in enumerate(dishes, start=1):
        name = d.get("name", "（未命名菜品）")
        reason = d.get("reason", "")
        ingredients = d.get("ingredients", []) or []
        steps = d.get("steps", []) or []

        lines.append(f"{i}. {name}")
        if reason:
            lines.append(f"   推荐理由：{reason}")
        if ingredients:
            lines.append("   食材： " + "、".join(str(x).strip() for x in ingredients if str(x).strip()))
        if steps:
            lines.append("   步骤：")
            for j, s in enumerate(steps, start=1):
                s = str(s).strip().replace("\r", "")
                if not s:
                    continue
                # 只展示前 120 字，避免一次返回太长；前端可以用 raw 完整展开
                if len(s) > 120:
                    s = s[:120] + "…"
                lines.append(f"     {j}) {s}")
        lines.append("")  # blank line between dishes
    return "\n".join(lines).strip()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _STORE, _TOKENIZER, _MODEL, _LLM_CFG, _GEN_LOCK

    # Basic logging (可按需替换为你项目里的 logging config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    # Load configs (env overrides, otherwise auto-detect defaults)
    root = _project_root()

    # Model directory (default: <repo>/Qwen3-0.6B)
    model_path = _env_or_default_path("MODEL_PATH", root / "Qwen3-0.6B")

    # RAG artifacts (default: <repo>/src/agentic_recipe/RAG[/rag_out]/...)
    try:
        rag_defaults = _default_rag_paths(root)
    except FileNotFoundError as e:
        raise RuntimeError(
            """无法自动定位 RAG 文件（rag.db / faiss.index / meta）。

请检查你的项目结构是否包含：
  - <repo>/src/agentic_recipe/RAG/rag_out/rag.db
  - <repo>/src/agentic_recipe/RAG/rag_out/qv_faiss.index（或 recipes_faiss.index）
  - <repo>/src/agentic_recipe/RAG/rag_out/qv_index_meta.json（或 recipes_meta.*）

如果你的文件名/路径不同，请用环境变量覆盖：DB_PATH / FAISS_PATH / META_PATH。"""
        ) from e

    db_path = _env_or_default_path("DB_PATH", rag_defaults["db_path"])
    faiss_path = _env_or_default_path("FAISS_PATH", rag_defaults["faiss_path"])
    meta_path = _env_or_default_path("META_PATH", rag_defaults["meta_path"])
    emb_model = os.getenv("EMB_MODEL", "BAAI/bge-m3")

    logger.info("Paths resolved: model=%s db=%s faiss=%s meta=%s", model_path, db_path, faiss_path, meta_path)

    logger.info("Initializing RAGStore ...")
    _STORE = RAGStore(db_path=db_path, faiss_path=faiss_path, meta_path=meta_path, emb_model_name=emb_model)

    logger.info("Loading tokenizer/model ...")
    _TOKENIZER = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    if _TOKENIZER.pad_token is None:
        _TOKENIZER.pad_token = _TOKENIZER.eos_token
    _TOKENIZER.padding_side = "left"

    _MODEL = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    _MODEL.eval()

    _LLM_CFG = LLMConfig()
    _GEN_LOCK = asyncio.Lock()

    logger.info("✅ FastAPI service started.")
    yield

    # Graceful shutdown
    logger.info("Shutting down ...")
    _SESSIONS.clear()


app = FastAPI(title="Recipe RAG Agent API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> Dict[str, Any]:
    ok = _STORE is not None and _TOKENIZER is not None and _MODEL is not None
    return {
        "ok": ok,
        "sessions": len(_SESSIONS),
        "device": str(getattr(_MODEL, "device", "")) if _MODEL is not None else "",
    }


@app.post("/reset")
def reset(req: ResetRequest) -> Dict[str, Any]:
    if req.session_id in _SESSIONS:
        _SESSIONS.pop(req.session_id, None)
        return {"ok": True}
    return {"ok": False, "error": "unknown_session"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    if _STORE is None or _TOKENIZER is None or _MODEL is None or _LLM_CFG is None or _GEN_LOCK is None:
        raise HTTPException(status_code=503, detail="Service not ready. Try again later.")

    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")

    session_id = req.session_id or str(uuid.uuid4())
    state = _SESSIONS.get(session_id)
    if state is None:
        state = DialogueState()
        _SESSIONS[session_id] = state

    # Serialize model generation
    async with _GEN_LOCK:
        raw = await run_in_threadpool(
            agent_step,
            state,
            _STORE,
            _TOKENIZER,
            _MODEL,
            user_text=text,
            llm_cfg=_LLM_CFG,
        )

    if raw == "__EXIT__":
        # CLI-only semantics; for API we just reset.
        _SESSIONS.pop(session_id, None)
        raw = "已退出当前会话。"

    rendered = _render_answer(raw) if req.render else None
    return ChatResponse(session_id=session_id, raw=raw, rendered=rendered)
