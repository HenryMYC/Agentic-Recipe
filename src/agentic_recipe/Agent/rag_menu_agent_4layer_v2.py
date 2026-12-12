# -*- coding: utf-8 -*-
"""
RAG 约束菜单 Agent（四层：Rule Gate -> LLM Router+Slot Filling -> Tools -> LLM JSON Generator）

你之前遇到的两个问题，本质原因：
1) “你好”后问了「忌口 + 食材」两件事，但程序只把其中一句当成 pending_question，
   下一轮用户同时给了忌口+食材时，只解析到了其中一项，导致反复追问。
2) 追问食材后，用户只回复“牛肉、土豆”，LLM Router 很容易判断成“只是补充信息/闲聊”，
   于是没能“恢复到上一轮的 menu 意图”，又开始兜圈子。

本版本修复点：
- pending 改成 pending_slots + pending_intent：追问缺槽位时，会记住“我在等什么”以及“补齐后要继续干什么”。
- 补槽位时，无论当时问的是啥，都会尝试同时抽取 pantry/taboos（LLM+规则兜底），避免漏抽。
- Router 输出同时包含 intent + slots（pantry/taboos/dish_query），且 Router 用 greedy（do_sample=False）提高稳定性。
- 加入“已用 recipe_id 记忆”，下一轮（比如第二天菜单/换一批）会自动避开重复。

运行：
  cd src/agentic_recipe/Agent
  python rag_menu_agent_4layer_v2.py ^
    --model_path "E:/Agentic recipe/Qwen3-0.6B" ^
    --db_path "../RAG/rag_out/rag.db" ^
    --faiss_path "../RAG/rag_out/qv_faiss.index" ^
    --meta_path "../RAG/rag_out/qv_index_meta.json" ^
    --emb_model "BAAI/bge-m3"

依赖：
  pip install transformers accelerate sentence-transformers faiss-cpu sqlite-utils
  (如用 GPU Faiss：pip install faiss-gpu；Windows 通常用 faiss-cpu 更顺)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import logging

import numpy as np

# --- RAG deps ---
try:
    import faiss  # type: ignore
except Exception as e:
    raise RuntimeError("需要先安装 faiss-cpu 或 faiss-gpu") from e

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception as e:
    raise RuntimeError("需要先安装 sentence-transformers") from e

# --- LLM deps ---
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

# 简易日志到文件，便于排查每层 LLM 输出
logging.basicConfig(
    filename="agent_trace1.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    encoding="utf-8",
)


# =========================
# Layer 0: Rule Gate
# =========================

_GREET_RE = re.compile(r"^(你好|您好|hi|hello|嗨|在吗|早上好|中午好|晚上好)[!！。.\s]*$", re.I)
_EXIT_RE = re.compile(r"^(退出|quit|exit|q)$", re.I)


def is_greeting(text: str) -> bool:
    return bool(_GREET_RE.match(text.strip()))


def is_exit(text: str) -> bool:
    return bool(_EXIT_RE.match(text.strip()))


# =========================
# Small utilities
# =========================

def _json_extract(s: str) -> Optional[str]:
    """
    从模型输出里抓第一个 JSON 对象（{...}）。
    - 允许包在 ```json ... ``` 里
    - 允许前后有少量多余文本
    """
    if not s:
        return None

    # 去掉 code fence
    s2 = re.sub(r"```(?:json)?", "", s, flags=re.I).replace("```", "").strip()

    # 优先找第一个 {...} 的平衡括号
    start = s2.find("{")
    if start < 0:
        return None

    depth = 0
    for i in range(start, len(s2)):
        if s2[i] == "{":
            depth += 1
        elif s2[i] == "}":
            depth -= 1
            if depth == 0:
                return s2[start : i + 1].strip()
    return None


def _safe_load_json(s: str) -> Optional[Dict[str, Any]]:
    js = _json_extract(s)
    if not js:
        return None
    try:
        obj = json.loads(js)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _maybe_norm(v: np.ndarray) -> np.ndarray:
    v = v.astype("float32", copy=False)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


def _dedup_keep_order(xs: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for x in xs:
        x = x.strip()
        if not x or x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


# =========================
# Simple regex fallback slot extractors
# =========================

def parse_ingredient_list(text: str) -> List[str]:
    """
    尽量从“有/只有/冰箱里/家里有”等自然句式里抽取食材列表（弱规则兜底）。
    """
    text = text.strip()
    # 1) 先抓“有xxx”这一段（允许没有冒号）
    m = re.search(r"(?:冰箱里|家里|现有|只有|就这些|就这点|食材)?(?:主要)?(?:有|只有)\s*[:：]?\s*([^\n。！？!?\r]+)", text)
    seg = m.group(1) if m else text

    # 2) 切分：顿号/逗号/空格/和/以及/、/;/|
    parts = re.split(r"[、，,;；|\s]+|和|以及|还有|再加", seg)
    out: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # 去掉明显的问句尾巴
        p = re.sub(r"(可以做什么.*|能做什么.*|有什么推荐.*|做什么菜.*|怎么办.*|怎么做.*)$", "", p).strip()
        # 过滤太长/明显不是食材
        if not p or len(p) > 12:
            continue
        # 常见泛词
        if p in {"食材", "东西", "材料", "一些", "家常", "晚餐"}:
            continue
        out.append(p)
    return _dedup_keep_order(out)


def parse_taboos(text: str) -> List[str]:
    """
    抽取忌口：不吃/过敏/不能吃/忌…（弱规则兜底）
    """
    text = text.strip()
    taboos: List[str] = []
    # “不吃X / 不能吃X / 过敏X”
    for pat in [r"不吃([^，,。;；\n]+)", r"不能吃([^，,。;；\n]+)", r"过敏([^，,。;；\n]+)", r"忌([^，,。;；\n]+)"]:
        for m in re.finditer(pat, text):
            seg = m.group(1).strip()
            # 切分
            parts = re.split(r"[、，,和及/\s]+", seg)
            for p in parts:
                p = p.strip()
                if not p:
                    continue
                # 去掉尾巴
                p = re.sub(r"(相关.*|之类.*|等.*)$", "", p).strip()
                if not p or len(p) > 12:
                    continue
                taboos.append(p)

    return _dedup_keep_order(taboos)


# =========================
# Layer 1: LLM Router + Slot Filling
# =========================

ROUTER_SYSTEM = r"""
你是一个“意图路由器 + 槽位抽取器”。你必须只输出 **一个 JSON 对象**，不要输出任何其它文字。

目标：根据用户输入判断意图，并尽量抽取槽位（食材、忌口、菜名/查询）。

允许的 intent:
- "chitchat": 闲聊/寒暄
- "menu": 让你根据现有食材推荐 1~3 道菜/配菜单
- "how_to": 问某道菜怎么做（做法/步骤）
- "health": 减脂/控糖/少油少盐等健康改良或健康菜单
- "rag_qa": 用户明确要“从菜谱库/检索到的菜谱片段”回答或追问细节
- "provide_info": 用户主要是在补充信息（只给了食材/只给了忌口/只说“没有忌口”）
- "other": 其它

输出 JSON schema:
{
  "intent": "...",
  "dish_query": "",              # how_to/rag_qa 常见，如 "土豆炖牛肉"
  "pantry": ["..."],             # 从用户句子里抽取到的食材（尽量短名词）
  "taboos": ["..."],             # 从用户句子里抽取到的忌口/过敏（尽量短名词）
  "wants_new": false             # 用户是否表达“换一批/不要这些/换个菜单/明天继续”等，true/false
}

抽取规则（尽量做到，但不要胡编）：
- pantry：来自“冰箱里/家里有/只有/现有食材”或显式列举的食材；只抽取食材名词，不要把整句话塞进去。
- taboos：来自“不吃/过敏/不能吃/忌口/避免”后面的食材名词。
- 如果用户说“没有忌口/无忌口”，taboos 输出空数组 [] 即可。
- wants_new：如果用户说“换一批/不要这个/换个菜单/明天/下一顿/再来一套/不同的”，输出 true。
"""

# 备注：把“当前状态”作为 router 的额外提示（可选）
ROUTER_CONTEXT_TEMPLATE = r"""
[当前已知信息]
- 已知忌口: {taboos}
- 已知冰箱食材: {pantry}
"""

def llm_chat(
    tokenizer: Any,
    model: Any,
    messages: List[Dict[str, str]],
    *,
    max_new_tokens: int = 2048,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = True,
) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    with torch.no_grad():
        out = model.generate(**inputs, generation_config=gen_cfg)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
    return text.strip()


def llm_router(tokenizer: Any, model: Any, user_text: str, state: "DialogueState") -> Dict[str, Any]:
    ctx = ROUTER_CONTEXT_TEMPLATE.format(
        taboos="、".join(state.taboos) if state.taboos else "（无）",
        pantry="、".join(state.pantry) if state.pantry else "（无）",
    )
    raw = llm_chat(
        tokenizer,
        model,
        [
            {"role": "system", "content": ROUTER_SYSTEM},
            {"role": "user", "content": ctx + "\n\n" + user_text},
        ],
        max_new_tokens=2048,
        temperature=0.0,
        top_p=1.0,
        do_sample=False,  # ✅ Router 用 greedy，稳定很多
    )
    obj = _safe_load_json(raw) or {}
    logging.info("[router raw]%s", raw)
    # 兜底字段
    intent = obj.get("intent") or "other"
    if intent not in {"chitchat", "menu", "how_to", "health", "rag_qa", "provide_info", "other"}:
        intent = "other"
    parsed = {
        "intent": intent,
        "dish_query": (obj.get("dish_query") or "").strip(),
        "pantry": obj.get("pantry") if isinstance(obj.get("pantry"), list) else [],
        "taboos": obj.get("taboos") if isinstance(obj.get("taboos"), list) else [],
        "wants_new": bool(obj.get("wants_new", False)),
        "raw": raw,
    }
    logging.info("[router parsed]%s", parsed)
    return parsed


# =========================
# Layer 2: Tools (retrieve + optional rerank)
# =========================

@dataclass
class QueryViewRow:
    qv_id: int
    view: str
    dish: str
    query: str
    recipe_id: int


@dataclass
class RecipeRow:
    recipe_id: int
    name: str
    dish: str
    ingredients: List[str]
    steps: List[str]


@dataclass
class RAGStore:
    db_path: Path
    faiss_path: Path
    meta_path: Path
    emb_model_name: str = "BAAI/bge-m3"

    # runtime
    conn: sqlite3.Connection = field(init=False)
    index: Any = field(init=False)
    meta: List[QueryViewRow] = field(init=False)
    embedder: Any = field(init=False)

    def __post_init__(self):
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.index = faiss.read_index(str(self.faiss_path))
        self.meta = self._load_meta(self.meta_path)
        self.embedder = SentenceTransformer(self.emb_model_name)

    def _load_meta(self, path: Path) -> List[QueryViewRow]:
        """
        qv_index_meta.json 里存的是索引元信息（embed_model 等），并不是逐条的 qv 列表。
        因此真正的 meta 从 SQLite 的 query_views 表读取。
        """
        rows: List[QueryViewRow] = []
        # 读取元信息文件只是为了校验存在，不用于内容
        if path.exists():
            try:
                json.load(path.open("r", encoding="utf-8"))
            except Exception:
                pass

        cur = self.conn.cursor()
        for r in cur.execute("SELECT qv_id, view, dish, query, recipe_id FROM query_views ORDER BY qv_id").fetchall():
            rows.append(
                QueryViewRow(
                    qv_id=int(r["qv_id"]),
                    view=str(r["view"]),
                    dish=str(r["dish"]),
                    query=str(r["query"]),
                    recipe_id=int(r["recipe_id"]),
                )
            )
        return rows

    def fts_search(self, query: str, *, views: Set[str], k: int = 30) -> List[Tuple[int, float]]:
        """
        返回 (qv_id, score)，score 越大越好
        """
        # 轻微清洗：FTS 不喜欢太多符号
        q = re.sub(r"[^\w\u4e00-\u9fff\s]+", " ", query).strip()
        if not q:
            return []
        cur = self.conn.cursor()
        # bm25: 越小越相关；我们取 -bm25 作为分数
        sql = """
        SELECT rowid AS qv_id, view, -bm25(query_views_fts) AS score
        FROM query_views_fts
        WHERE query_views_fts MATCH ?
        ORDER BY bm25(query_views_fts) ASC
        LIMIT ?
        """
        out: List[Tuple[int, float]] = []
        for row in cur.execute(sql, (q, int(k))).fetchall():
            if row["view"] not in views:
                continue
            out.append((int(row["qv_id"]), float(row["score"])))
        return out

    def vector_search(self, query: str, *, views: Set[str], k: int = 60) -> List[Tuple[int, float]]:
        emb = self.embedder.encode([query], show_progress_bar=False)
        emb = _maybe_norm(np.asarray(emb))
        D, I = self.index.search(emb, int(k))  # type: ignore
        out: List[Tuple[int, float]] = []
        for score, idx in zip(D[0].tolist(), I[0].tolist()):
            if idx < 0 or idx >= len(self.meta):
                continue
            qv = self.meta[idx]
            if qv.view not in views:
                continue
            out.append((qv.qv_id, float(score)))
        return out

    def fetch_recipes(self, recipe_ids: List[int]) -> Dict[int, RecipeRow]:
        if not recipe_ids:
            return {}
        cur = self.conn.cursor()
        placeholders = ",".join(["?"] * len(recipe_ids))
        # build_rag_index_sqlite_faiss.py schema: ingredients_json / instructions_json
        sql = f"SELECT recipe_id, name, dish, ingredients_json, instructions_json FROM recipes WHERE recipe_id IN ({placeholders})"
        rows = cur.execute(sql, tuple(recipe_ids)).fetchall()
        out: Dict[int, RecipeRow] = {}
        for r in rows:
            out[int(r["recipe_id"])] = RecipeRow(
                recipe_id=int(r["recipe_id"]),
                name=str(r["name"]),
                dish=str(r["dish"]),
                ingredients=json.loads(r["ingredients_json"] or "[]"),
                steps=json.loads(r["instructions_json"] or "[]"),
            )
        return out

    def fetch_query_views(self, qv_ids: List[int]) -> Dict[int, QueryViewRow]:
        if not qv_ids:
            return {}
        cur = self.conn.cursor()
        placeholders = ",".join(["?"] * len(qv_ids))
        sql = f"SELECT qv_id, view, dish, query, recipe_id FROM query_views WHERE qv_id IN ({placeholders})"
        rows = cur.execute(sql, tuple(qv_ids)).fetchall()
        out: Dict[int, QueryViewRow] = {}
        for r in rows:
            out[int(r["qv_id"])] = QueryViewRow(
                qv_id=int(r["qv_id"]),
                view=str(r["view"]),
                dish=str(r["dish"]),
                query=str(r["query"]),
                recipe_id=int(r["recipe_id"]),
            )
        return out


def retrieve_recipes(
    store: RAGStore,
    *,
    query: str,
    views: List[str],
    k: int = 12,
    exclude_recipe_ids: Set[int] | None = None,
) -> List[Dict[str, Any]]:
    """
    Tool: retrieve_recipes() —— 混合召回（向量 + FTS）
    输出：List[dict]，每条至少包含 recipe_id/dish/view/query/ingredients/steps
    """
    exclude_recipe_ids = exclude_recipe_ids or set()
    view_set = set(views)

    vec = store.vector_search(query, views=view_set, k=80)
    fts = store.fts_search(query, views=view_set, k=80)

    # 统一成 qv_id -> (vec_score, fts_score)
    comb: Dict[int, Dict[str, float]] = {}
    for qv_id, s in vec:
        comb.setdefault(qv_id, {})["vec"] = max(comb.get(qv_id, {}).get("vec", -1e9), s)
    for qv_id, s in fts:
        comb.setdefault(qv_id, {})["fts"] = max(comb.get(qv_id, {}).get("fts", -1e9), s)

    if not comb:
        return []

    # 简单归一化：按 rank 赋分（更稳，避免不同 scorer 尺度不一致）
    def rank_score(items: List[Tuple[int, float]]) -> Dict[int, float]:
        items = sorted(items, key=lambda x: x[1], reverse=True)
        out: Dict[int, float] = {}
        for rank, (qid, _) in enumerate(items[:200]):
            out[qid] = 1.0 / (1.0 + rank)  # 1, 1/2, 1/3...
        return out

    vec_rank = rank_score([(k, v.get("vec", -1e9)) for k, v in comb.items()])
    fts_rank = rank_score([(k, v.get("fts", -1e9)) for k, v in comb.items()])

    # 融合
    fused: List[Tuple[int, float]] = []
    for qv_id in comb.keys():
        fused.append((qv_id, 0.65 * vec_rank.get(qv_id, 0.0) + 0.35 * fts_rank.get(qv_id, 0.0)))
    fused.sort(key=lambda x: x[1], reverse=True)

    # 取 top qv，拉取 recipe
    top_qv_ids = [qid for qid, _ in fused[: max(60, k * 5)]]
    qv_map = store.fetch_query_views(top_qv_ids)
    recipe_ids = [qv_map[qid].recipe_id for qid in top_qv_ids if qid in qv_map]
    recipe_ids_uniq: List[int] = []
    _seen_r: Set[int] = set()
    for rid in recipe_ids:
        if rid in _seen_r:
            continue
        _seen_r.add(rid)
        recipe_ids_uniq.append(int(rid))
    recipes = store.fetch_recipes(recipe_ids_uniq)

    # 组合输出 + 去重 dish + 排除已用 recipe_id
    out: List[Dict[str, Any]] = []
    seen_dish: Set[str] = set()
    for qv_id, score in fused:
        qv = qv_map.get(qv_id)
        if not qv:
            continue
        if qv.recipe_id in exclude_recipe_ids:
            continue
        rec = recipes.get(qv.recipe_id)
        if not rec:
            continue
        if qv.dish in seen_dish:
            continue
        seen_dish.add(qv.dish)
        out.append(
            {
                "qv_id": qv.qv_id,
                "view": qv.view,
                "dish": qv.dish,
                "query": qv.query,
                "recipe_id": rec.recipe_id,
                "name": rec.name,
                "ingredients": rec.ingredients,
                "steps": rec.steps,
                "score": float(score),
            }
        )
        if len(out) >= k:
            break
    return out


# =========================
# Layer 3: LLM JSON Generator (strict schema)
# =========================

MENU_SYSTEM = r"""
你是一名家庭厨师。你必须只输出 **一个 JSON 对象**，不要输出任何其它文字。

强约束：
- 顶层必须是 {"dishes":[...]}（只能有这一个 JSON 对象）
- dishes 是数组；每个元素必须包含：name, reason, ingredients, steps
- ingredients 必须是字符串数组；steps 必须是字符串数组（每道菜 3~5 步）
- 不要输出 markdown，不要输出 ```，不要输出 <think> 或任何解释性文字
"""

MENU_USER_TEMPLATE = r"""
[用户需求]
{user_text}

[已知忌口/过敏]
{taboos}

[冰箱食材（优先使用；允许少量补充常见调味料/配菜，不要名贵食材）]
{pantry}

[候选菜谱（必须从中选菜名；不要发明离谱搭配；尽量避免重复）]
{candidates}

输出一个 JSON 对象，满足 schema：
{{
  "dishes": [
    {{
      "name": "...",
      "reason": "...",
      "ingredients": ["..."],
      "steps": ["...","..."]
    }}
  ]
}}
"""

HOWTO_SYSTEM = MENU_SYSTEM

HOWTO_USER_TEMPLATE = r"""
[用户问题]
{user_text}

[已知忌口/过敏]
{taboos}

[候选菜谱（请优先选最匹配的一道，并按其步骤整理；不要杜撰）]
{candidates}

输出一个 JSON 对象：{"dishes":[...]}，其中 dishes 只需要 1 道菜。
"""


def _compact_candidates(cands: List[Dict[str, Any]], max_n: int = 8) -> str:
    # 压缩候选，避免 prompt 过长
    slim = []
    for c in cands[:max_n]:
        slim.append(
            {
                "recipe_id": c["recipe_id"],
                "dish": c["dish"],
                "ingredients": c["ingredients"][:12],
                "steps": c["steps"][:10],
            }
        )
    return json.dumps(slim, ensure_ascii=False)


def generate_menu_json(
    tokenizer: Any,
    model: Any,
    *,
    user_text: str,
    pantry: List[str],
    taboos: List[str],
    candidates: List[Dict[str, Any]],
    mode: str = "menu",
) -> Dict[str, Any]:
    cand_text = _compact_candidates(candidates, max_n=8)
    taboos_str = "?".join(taboos) if taboos else "???"
    pantry_str = "?".join(pantry) if pantry else "???"

    if mode == "how_to":
        user_prompt = (
            HOWTO_USER_TEMPLATE
            .replace("{user_text}", user_text)
            .replace("{taboos}", taboos_str)
            .replace("{pantry}", pantry_str)
            .replace("{candidates}", cand_text)
        )
        sys_prompt = HOWTO_SYSTEM
    else:
        user_prompt = (
            MENU_USER_TEMPLATE
            .replace("{user_text}", user_text)
            .replace("{taboos}", taboos_str)
            .replace("{pantry}", pantry_str)
            .replace("{candidates}", cand_text)
        )
        sys_prompt = MENU_SYSTEM
    raw = llm_chat(
        tokenizer,
        model,
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
        max_new_tokens=2048,
        temperature=0.2,
        top_p=0.9,
        do_sample=True,
    )
    logging.info("[gen mode=%s user=%s]prompt=%s", mode, user_text, user_prompt)
    logging.info("[gen raw]%s", raw)
    obj = _safe_load_json(raw)
    if obj is None or "dishes" not in obj:
        # 最差兜底：返回空 schema，避免崩溃
        return {"dishes": []}
    logging.info("[gen parsed]%s", obj)
    return obj


# =========================
# Dialogue state + main loop
# =========================

@dataclass
class DialogueState:
    pantry: List[str] = field(default_factory=list)
    taboos: List[str] = field(default_factory=list)
    asked_taboos: bool = False

    # “追问缺槽位”状态
    pending_slots: Set[str] = field(default_factory=set)  # {"pantry","taboos"}
    pending_intent: Optional[str] = None  # e.g. "menu"/"how_to"/"health"
    pending_user_text: Optional[str] = None  # 原始需求句（用于补齐后继续）

    # “避免重复”
    used_recipe_ids: Set[int] = field(default_factory=set)

    last_intent: Optional[str] = None

    def update_pantry(self, items: List[str]) -> None:
        cleaned = _dedup_keep_order(self.pantry + items)
        self.pantry = cleaned

    def update_taboos(self, items: List[str]) -> None:
        cleaned = _dedup_keep_order(self.taboos + items)
        self.taboos = cleaned


def ask_for_slots(state: DialogueState) -> str:
    qs = []
    if "taboos" in state.pending_slots:
        qs.append("你有没有忌口/过敏（例如海鲜、花生、乳制品、不能吃辣）？没有就回答“没有”。")
    if "pantry" in state.pending_slots:
        qs.append("冰箱里现在主要有哪些食材？可以用顿号分隔，比如：牛肉、土豆、洋葱。")
    return "\n".join(qs) if qs else "你还想做什么菜？"


def agent_step(
    state: DialogueState,
    store: RAGStore,
    tokenizer: Any,
    model: Any,
    user_text: str,
) -> str:
    user_text = user_text.strip()
    if not user_text:
        return "你想做什么？比如：‘牛肉、土豆能做什么菜’ 或 ‘土豆炖牛肉怎么做’。"

    # ===== Layer 0: Rule Gate =====
    if is_greeting(user_text):
        # 不直接输出菜谱，先引导收集
        state.pending_slots = {"taboos", "pantry"}
        state.pending_intent = None
        state.pending_user_text = None
        return "你好～我可以帮你配菜单或查菜谱做法。\n" + ask_for_slots(state)

    # ===== Follow-up: pending slots =====
    if state.pending_slots:
        # 这里不管之前问的是什么，都同时尝试抽取 taboos/pantry
        # 1) 先用 router（更强），失败再规则兜底
        r = llm_router(tokenizer, model, user_text, state)
        pantry = r.get("pantry") or []
        taboos = r.get("taboos") or []
        if not pantry:
            pantry = parse_ingredient_list(user_text)
        if not taboos and not re.search(r"(没有忌口|无忌口|都能吃)", user_text):
            taboos = parse_taboos(user_text)

        if pantry:
            state.update_pantry(pantry)
            state.pending_slots.discard("pantry")
        if taboos or re.search(r"(没有忌口|无忌口|都能吃)", user_text):
            state.asked_taboos = True
            if taboos:
                state.update_taboos(taboos)
            state.pending_slots.discard("taboos")

        # 仍缺
        if state.pending_slots:
            return ask_for_slots(state)

        # 槽位补齐：恢复到 pending_intent（如果有）
        if state.pending_intent:
            intent = state.pending_intent
            original_need = state.pending_user_text or user_text
            state.pending_intent = None
            state.pending_user_text = None
            # 继续执行，不再调用 router
            return execute_intent(state, store, tokenizer, model, intent, original_need, wants_new=False)

        # 没有 pending_intent：让 router 再判断一次意图（例如用户只是提供信息）
        # fallthrough

    # ===== Layer 1: Router =====
    r = llm_router(tokenizer, model, user_text, state)
    state.update_pantry([x for x in r["pantry"] if isinstance(x, str)])
    if r["taboos"]:
        state.update_taboos([x for x in r["taboos"] if isinstance(x, str)])
        state.asked_taboos = True
    if re.search(r"(没有忌口|无忌口|都能吃)", user_text):
        state.asked_taboos = True

    intent = r["intent"]
    wants_new = r["wants_new"]

    # provide_info：如果只是补充食材/忌口，把它当作“补槽位”，并给下一步引导
    if intent == "provide_info":
        # 如果用户只补了食材，但还没说要做什么，问他想做菜单还是查做法
        if state.pantry or state.taboos:
            return "收到～你想让我：\n1) 根据食材配 1~3 道菜/今日菜单；还是\n2) 查某道菜怎么做？\n（直接说‘配菜单’或‘xxx怎么做’即可）"
        return "你想做什么？比如：‘牛肉、土豆能做什么菜’ 或 ‘土豆炖牛肉怎么做’。"

    if intent == "chitchat":
        return "我可以帮你配菜单或查菜谱做法～你有没有忌口/过敏？冰箱里现在主要有哪些食材？"

    # ===== Decide missing slots + set pending =====
    # 规则：menu/health 至少需要 pantry；taboos 不强制，但如果没问过会先问一次（用于安全/一致性）
    need_slots: Set[str] = set()
    if intent in {"menu", "health"} and not state.pantry:
        need_slots.add("pantry")
    if intent in {"menu", "health", "how_to", "rag_qa"} and (not state.asked_taboos and not state.taboos):
        need_slots.add("taboos")

    if need_slots:
        state.pending_slots = need_slots
        state.pending_intent = intent
        state.pending_user_text = user_text
        return ask_for_slots(state)

    # ===== Layer 2/3: execute intent =====
    return execute_intent(state, store, tokenizer, model, intent, user_text, wants_new=wants_new)


def execute_intent(
    state: DialogueState,
    store: RAGStore,
    tokenizer: Any,
    model: Any,
    intent: str,
    user_text: str,
    *,
    wants_new: bool,
) -> str:
    state.last_intent = intent

    # 简单把“下一顿/明天/换一批”当成 wants_new
    if re.search(r"(换一批|换个|不要这些|明天|下一顿|再来一套|不同的|别重复)", user_text):
        wants_new = True

    exclude = set(state.used_recipe_ids) if wants_new else set()

    # ===== Tool: retrieve_recipes =====
    if intent == "how_to":
        q = user_text
        views = ["how_to"]
        cands = retrieve_recipes(store, query=q, views=views, k=8, exclude_recipe_ids=exclude)
        if not cands:
            return "我在菜谱库里没检索到很匹配的做法。你能再补充：这道菜的别名/关键食材吗？"
        obj = generate_menu_json(tokenizer, model, user_text=user_text, pantry=state.pantry, taboos=state.taboos, candidates=cands, mode="how_to")
        # 记录已用 recipe_id，避免下一次重复
        for c in cands[:2]:
            state.used_recipe_ids.add(int(c["recipe_id"]))
        return json.dumps(obj, ensure_ascii=False)

    if intent == "health":
        # 健康菜单：用 health view，query 加上健康关键词
        q = user_text + " 少油 少盐 更健康"
        views = ["health", "ingredient"]
        cands = retrieve_recipes(store, query=q, views=views, k=10, exclude_recipe_ids=exclude)
        if not cands:
            cands = retrieve_recipes(store, query=user_text, views=["ingredient"], k=10, exclude_recipe_ids=exclude)
        obj = generate_menu_json(tokenizer, model, user_text=user_text, pantry=state.pantry, taboos=state.taboos, candidates=cands, mode="menu")
        for c in cands[:3]:
            state.used_recipe_ids.add(int(c["recipe_id"]))
        return json.dumps(obj, ensure_ascii=False)

    if intent in {"menu", "rag_qa", "other"}:
        # menu / rag_qa：优先 ingredient view
        q = user_text
        views = ["ingredient", "how_to", "health"]
        cands = retrieve_recipes(store, query=q, views=views, k=10, exclude_recipe_ids=exclude)

        if not cands and state.pantry:
            # 再用 pantry 拼个 query
            q2 = " ".join(state.pantry) + " 家常菜"
            cands = retrieve_recipes(store, query=q2, views=["ingredient"], k=10, exclude_recipe_ids=exclude)

        if not cands:
            return "我在菜谱库里没检索到合适的候选。你能再补充 1~2 个关键食材或你想吃的菜系吗？"

        obj = generate_menu_json(tokenizer, model, user_text=user_text, pantry=state.pantry, taboos=state.taboos, candidates=cands, mode="menu")
        for c in cands[:3]:
            state.used_recipe_ids.add(int(c["recipe_id"]))
        return json.dumps(obj, ensure_ascii=False)

    # fallback
    return "你想让我做什么？比如：‘配菜单’ / ‘xxx怎么做’ / ‘减脂晚餐’。"


# =========================
# CLI
# =========================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default=r"E:\Agentic recipe\Qwen3-0.6B")
    p.add_argument("--db_path", type=str, default=r"E:\Agentic recipe\src\agentic_recipe\RAG\rag_out\rag.db")
    p.add_argument("--faiss_path", type=str, default=r"E:\Agentic recipe\src\agentic_recipe\RAG\rag_out\qv_faiss.index")
    p.add_argument("--meta_path", type=str, default=r"E:\Agentic recipe\src\agentic_recipe\RAG\rag_out\qv_index_meta.json")
    p.add_argument("--emb_model", type=str, default="BAAI/bge-m3")
    return p.parse_args()


def main():
    args = parse_args()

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

    state = DialogueState()

    print("✅ RAG 菜单 Agent（四层 v2）已启动。输入你的问题（Ctrl+C 退出）。\n")
    while True:
        try:
            user_text = input("User> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if is_exit(user_text):
            print("Bye.")
            break

        resp = agent_step(state, store, tokenizer, model, user_text)
        print("\nAssistant>\n" + resp + "\n")


if __name__ == "__main__":
    main()
