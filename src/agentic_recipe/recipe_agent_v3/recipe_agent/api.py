"""Single-process HTTP adapter. Session mutations and duplicate detection are atomic."""

from __future__ import annotations

from argparse import Namespace
from contextlib import asynccontextmanager, closing, nullcontext
from copy import deepcopy
from time import perf_counter
import json
import secrets
import logging
import os
from pathlib import Path
from typing import Literal
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ... import __version__
from .runtime import distinct_paths
from .harness import run_turn
from .memory import local_day, MemoryTurn
from .tools import ToolRuntime, ToolError, Budget
from .sessions import Sessions, Session
from .telemetry import rates, summarize, trace_sink, http_event
from .food_filter import candidate_violates_taboos
from .memory_store import MemoryStore, ProfileConflict
from .renderer import render
from .runtime import runtime
from .state import DialogueState

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    text: str = Field(..., max_length=2048)
    session_id: str | None = Field(None, max_length=128)
    render: bool = True
    request_id: str | None = Field(None, min_length=1, max_length=128)
    planner: Literal["auto", "greedy", "beam", "exact"] = "auto"
    expected_version: int | None = Field(None, ge=0)


class ChatResponse(BaseModel):
    session_id: str
    raw: str
    rendered: str | None = None
    trace_id: str
    state_version: int
    memory_version: int
    status: str
    menu: list[dict]
    planning: dict | None = None
    adaptation: dict | None = None
    evidence: list[dict]
    warnings: list[str]
    context: dict
    trace: dict
    closed: bool = False


class ResetRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)


class EvidenceRequest(ResetRequest):
    trace_id: str = Field(..., min_length=1, max_length=64)
    recipe_id: int = Field(..., gt=0, strict=True)


def _context(state):
    return dict(
        pantry=state.pantry,
        taboos=state.taboos,
        people=state.people,
        exceptions=state.exceptions,
        active_ids=state.last_recipe_ids,
        invalid_ids=state.invalid_recipe_ids,
        can_undo=bool(state.history),
        pending=sorted(state.pending_slots),
    )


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
    db_candidates.extend(
        [
            rag_out / "rag_keep.db",
            rag_out / "rag.db",
            rag_out / "recipes.db",
        ]
    )

    # FAISS index
    faiss_candidates.extend(
        [
            rag_out / "qv_faiss_keep.index",
            rag_out / "qv_faiss.index",
            rag_out / "recipes_faiss.index",
        ]
    )

    out: dict[str, Path] = {}
    out["db_path"] = _first_existing(db_candidates)
    out["faiss_path"] = _first_existing(faiss_candidates)
    out["meta_path"] = meta_path
    return out


def _runtime_config():
    paths = ("MODEL_PATH", "DB_PATH", "FAISS_PATH", "META_PATH", "EMB_MODEL")
    wants_corpus = bool(
        os.getenv("RECIPE_KNOWLEDGE_DIR") or os.getenv("RECIPE_CORPUS_DIR") or os.getenv("RECIPE_RETRIEVER")
    )
    external = any(os.getenv(k) for k in paths)
    mode = os.getenv("RECIPE_MODE") or ("corpus" if wants_corpus else "full" if external else "fts")
    if (mode == "corpus" and external) or (wants_corpus and mode != "corpus"):
        raise ValueError("下厨房索引参数不可与 demo 或外部生成模型参数混用")
    if mode == "corpus":
        return mode, Namespace(
            knowledge_dir=os.getenv("RECIPE_KNOWLEDGE_DIR") or None,
            corpus_dir=os.getenv("RECIPE_CORPUS_DIR"),
            retriever=os.getenv("RECIPE_RETRIEVER"),
        )
    if mode != "full":
        return mode, Namespace()
    root = _project_root()
    if all(os.getenv(k) for k in paths[1:4]):
        defaults = {k.lower(): Path(os.environ[k]) for k in paths[1:4]}
    else:
        defaults = _default_rag_paths(root)
    return mode, Namespace(
        model_path=_env_or_default_path("MODEL_PATH", root / "Qwen3-0.6B"),
        emb_model=os.getenv("EMB_MODEL"),
        **{key: _env_or_default_path(key.upper(), path) for key, path in defaults.items()},
    )


def create_app() -> FastAPI:
    # Legacy Hugging Face generation shares mutable sampler and device state.
    legacy_lock = Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        mode, args = _runtime_config()
        app.state.sessions = Sessions()
        app.state.prices = rates()
        path = os.getenv("RECIPE_MEMORY_DB")
        tokens = json.loads(os.getenv("RECIPE_USER_TOKENS", "{}"))
        if (
            not isinstance(tokens, dict)
            or bool(path) != bool(tokens)
            or any(
                not key.strip()
                or key != key.strip()
                or len(key) > 128
                or not isinstance(val, str)
                or not val.isascii()
                or len(val) < 24
                or any(c.isspace() for c in val)
                for key, val in tokens.items()
            )
            or len(set(tokens.values())) != len(tokens)
        ):
            raise ValueError("个人模式需要同时配置记忆库和每人独立的访问令牌")
        trace = os.getenv("RECIPE_TRACE_FILE")
        if not distinct_paths(path, Path(trace).expanduser() if trace else None):
            raise ValueError("记忆库和 Trace 文件须分别保存")
        db = closing(MemoryStore(path)) if path else nullcontext()
        with (
            db as profiles,
            runtime(mode, args) as resources,
            trace_sink(trace) as emit,
        ):
            app.state.emit = emit
            app.state.profiles = profiles
            app.state.tokens = tokens
            app.state.resources = resources
            app.state.mode = mode
            try:
                yield
            finally:
                app.state.sessions = None
                app.state.resources = None

    app = FastAPI(title="Recipe RAG Agent API", version=__version__, lifespan=lifespan)

    def identity(auth):
        if app.state.profiles is None:
            return None
        if auth and auth.startswith("Bearer ") and auth.isascii():
            for name, token in app.state.tokens.items():
                if secrets.compare_digest(auth[7:], token):
                    return app.state.profiles.user(name)
        raise HTTPException(401, "Valid bearer token required")

    @app.middleware("http")
    async def response_headers(request, call_next):
        measured = request.url.path in ("/chat", "/profile", "/reset", "/evidence")
        started = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            if measured and request.method == "POST":
                event = http_event(request, status, started)
                logger.info("recipe_trace %s", json.dumps(event))
                if app.state.emit:
                    from starlette.concurrency import run_in_threadpool

                    await run_in_threadpool(app.state.emit, event)
        if measured:
            response.headers["Cache-Control"] = "no-store"
        if request.url.path == "/":
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
            )
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/health")
    def health():
        store, _, model = app.state.resources
        if app.state.mode == "corpus":
            model = store.embedder
        return dict(
            ok=True,
            sessions=app.state.sessions.count(),
            device=str(getattr(model, "device", "cpu")),
            mode=app.state.mode,
            **(
                dict(
                    knowledge_version=store.knowledge_version,
                    retriever=store.method,
                    index_version=store.index_version,
                )
                if app.state.mode == "corpus"
                else {}
            ),
        )

    @app.get("/capabilities")
    def capabilities():
        store, _, model = app.state.resources
        return dict(
            mode=app.state.mode,
            personal=app.state.profiles is not None,
            engine="mlx"
            if getattr(store, "generator", None)
            else "legacy"
            if model is not None
            else "rules",
            retriever=getattr(store, "method", app.state.mode),
            adaptation=app.state.mode == "fts" or getattr(store, "catalog", None) is not None,
        )

    def scope(user, sid):
        return app.state.sessions.acquire((user.owner if user else "anonymous", sid))

    @app.post("/profile")
    def profile(req: ResetRequest, authorization: str | None = Header(None)):
        user = identity(authorization)
        with scope(user, req.session_id) as slot:
            state = deepcopy(slot.session.state) if slot.session else DialogueState()
            view = MemoryTurn(state, user, local_day(), app.state.resources[0].index_version)
            view.apply(state, "/memory", None)
            return dict(
                context=_context(state),
                state_version=state.state_version,
                memory_version=view.profile.version,
                feedback_count=len(view.profile.feedback),
                facts=[
                    dict(
                        category=f.category,
                        entity=f.entity,
                        scope=f.scope,
                        subject=f.subject,
                        starts_on=f.starts_on,
                    )
                    for f in view.facts
                ],
            )

    @app.post("/evidence")
    def evidence(req: EvidenceRequest, authorization: str | None = Header(None)):
        user = identity(authorization)
        with scope(user, req.session_id) as slot:
            session = slot.session
            record = session and session.citations.get((req.trace_id, req.recipe_id))
            if not record:
                raise HTTPException(404, "Unknown citation")
            citation, date, version, restrictions = record
            state, store = session.state, app.state.resources[0]

            def stale():
                return (
                    date != local_day()
                    or version != state.memory_version
                    or (user and version != user.read().version)
                    or restrictions != (state.taboos, state.exceptions)
                    or citation["index_version"] != store.index_version
                )

            if stale():
                raise HTTPException(409, "Stale citation")
            try:
                ref = ToolRuntime(store, Budget()).call("get_recipe", ids=[req.recipe_id])[req.recipe_id]
            except ToolError as exc:
                raise HTTPException(503, "Source unavailable") from exc
            if stale() or candidate_violates_taboos(ref, state.taboos, state.exceptions)[0]:
                raise HTTPException(409, "Restricted citation")
            return dict(
                **citation,
                name=ref.get("original_title") or ref["name"],
                ingredients=ref["ingredients"],
                steps=ref["steps"],
            )

    @app.post("/reset")
    def reset(req: ResetRequest, authorization: str | None = Header(None)):
        user = identity(authorization)
        with scope(user, req.session_id) as slot:
            if slot.session is not None:
                slot.session = None
                return {"ok": True}
            return {"ok": False, "error": "unknown_session"}

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest, request: Request, authorization: str | None = Header(None)):
        user = identity(authorization)
        text = req.text.strip()
        if not text:
            raise HTTPException(400, "Empty text")
        sid = req.session_id or str(uuid4())
        owner_key = (user.owner if user else "anonymous", sid)
        key = req.request_id
        payload = (text, req.render, req.expected_version, req.planner)
        start = perf_counter()
        with (
            app.state.sessions.acquire(owner_key) as slot,
            legacy_lock if app.state.mode == "full" else nullcontext(),
        ):
            wait_ms = 1000 * (perf_counter() - start)
            session = slot.session or Session()
            if key and key in session.responses:
                previous, response, date, restrictions = session.responses[key]
                if previous != payload:
                    raise HTTPException(409, "request_id reused with a different payload")
                if (
                    date != local_day()
                    or session.state.memory_version != response.memory_version
                    or restrictions != (session.state.taboos, session.state.exceptions)
                    or (user and user.read().version != response.memory_version)
                ):
                    raise HTTPException(409, "profile changed since original response")
                request.state.replay = True
                request.state.trace_id = response.trace_id
                return response
            if req.expected_version is not None and req.expected_version != session.state.state_version:
                raise HTTPException(409, "stale state_version")
            day = local_day()
            try:
                result = run_turn(
                    session.state,
                    *app.state.resources,
                    user_text=text,
                    user_memory=user,
                    day=day,
                    planner=req.planner,
                )
            except ProfileConflict as exc:
                raise HTTPException(409, "profile changed during request") from exc
            trace = summarize(result.trace, wait_ms, app.state.prices)
            request.state.trace_id = result.trace["trace_id"]
            request.state.trace = trace
            raw = result.raw
            if raw == "__EXIT__":
                slot.session = None
                raw = "已退出当前会话。"
            else:
                slot.session = session
                for citation in result.evidence:
                    session.citations[(result.trace["trace_id"], citation["recipe_id"])] = (
                        citation,
                        day,
                        result.trace["memory"]["version"],
                        (session.state.taboos, session.state.exceptions),
                    )
                while len(session.citations) > 64:
                    session.citations.popitem(last=False)
            response = ChatResponse(
                trace=trace,
                context=_context(session.state),
                closed=slot.session is None,
                session_id=sid,
                raw=raw,
                rendered=render(raw) if req.render else None,
                **result.fields(),
            )
            if key:
                session.responses[key] = (
                    payload,
                    response,
                    day,
                    (session.state.taboos, session.state.exceptions),
                )
                if len(session.responses) > 64:
                    session.responses.popitem(last=False)
            return response

    app.mount("/", StaticFiles(directory=Path(__file__).with_name("web"), html=True), name="web")
    return app


app = create_app()
