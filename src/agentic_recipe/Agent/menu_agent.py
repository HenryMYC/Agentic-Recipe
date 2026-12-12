# -*- coding: utf-8 -*-
"""
RAG 约束菜单 Agent（Tool/Function calling 范式，单文件可直接跑）

实现：
1) retrieve_recipes(): 向量 + SQLite FTS 混合召回
2) rerank(): 可选（有 FlagReranker 就用，否则退化到 rule-based）
3) generate_menu_json(): 强约束输出 {"dishes":[...]} JSON
4) 忌口持久化：多轮对话状态机
5) 复用上一轮检索结果：不满意/第二天 -> 避免重复菜

依赖（建议）：
- transformers, torch
- faiss-cpu (Windows 用 faiss-cpu / Linux 可用 faiss-gpu)
- numpy
- SQLite 自带
- (可选) FlagEmbedding 作为 embedding / rerank

运行示例：
python rag_menu_agent.py ^
  --model_path "E:/Agentic recipe/Qwen3-0.6B-Instruct" ^
  --sqlite_db  "E:/Agentic recipe/rag/recipes.db" ^
  --faiss_index "E:/Agentic recipe/rag/recipes.faiss" ^
  --embed_backend flag ^
  --rerank on

注意：本脚本假设你的 SQLite 里有：
- recipes 表：至少包含 id(int), dish(text), name(text), recipeIngredient(json), recipeInstructions(json), tags(json), keywords(json), rag_text(text)
- recipes_fts FTS5 表：至少包含 recipe_id(int) + content(text) （或 rag_text）
如果你的字段名不同，在 fetch_recipes()/fts_search() 里改一下 SQL 即可。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---- 可选依赖：faiss ----
try:
    import faiss  # type: ignore
except Exception as e:
    faiss = None

# ---- 可选依赖：Embedding / Rerank ----
FLAG_AVAILABLE = False
SENTENCE_T_AVAILABLE = False
try:
    from FlagEmbedding import BGEM3FlagModel  # type: ignore
    from FlagEmbedding import FlagReranker  # type: ignore
    FLAG_AVAILABLE = True
except Exception:
    FLAG_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
    SENTENCE_T_AVAILABLE = True
except Exception:
    SENTENCE_T_AVAILABLE = False

# ---- LLM ----
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# =============================================================================
# 小工具
# =============================================================================

def safe_json_loads(s: str) -> Any:
    return json.loads(s)

def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)

def normalize_vec(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    n = np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12
    return x / n

def extract_json_object(text: str) -> Optional[str]:
    """
    尽可能从模型输出中抽取一个 JSON 对象/数组串：
    - 去掉 ```json fences
    - 去掉 <think>...</think>（如果残留）
    - 找第一个 { 或 [
    - 用括号计数找闭合
    """
    if not text:
        return None

    # 去 <think> 残留（评测脚本提到会抽掉，但这里做兜底）
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)

    # 去 code fence
    text = re.sub(r"```(?:json)?", "", text, flags=re.I).strip()
    text = text.replace("```", "").strip()

    # 找起点
    m = re.search(r"[\{\[]", text)
    if not m:
        return None
    start = m.start()
    s = text[start:]

    # 括号计数（支持 {} 或 [] 顶层）
    stack = []
    for i, ch in enumerate(s):
        if ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack:
                continue
            left = stack.pop()
            if (left == "{" and ch != "}") or (left == "[" and ch != "]"):
                # 不匹配，放弃
                return None
            if not stack:
                return s[: i + 1].strip()

    return None

def ensure_dishes_schema(obj: Any) -> Tuple[bool, Dict[str, Any]]:
    """
    允许模型返回：
    - {"dishes":[...]}
    - [{"name":...}, ...]  -> 自动包一层 {"dishes": [...]}
    - {"dishes": {...}}    -> 自动改为 list
    并为每道菜补齐字段。
    """
    ok = True

    if isinstance(obj, list):
        obj = {"dishes": obj}

    if not isinstance(obj, dict):
        return False, {"dishes": []}

    dishes = obj.get("dishes")
    if isinstance(dishes, dict):
        dishes = [dishes]
    if not isinstance(dishes, list):
        ok = False
        dishes = []

    fixed: List[Dict[str, Any]] = []
    for d in dishes:
        if not isinstance(d, dict):
            ok = False
            continue
        name = str(d.get("name", "")).strip()
        reason = str(d.get("reason", "")).strip()
        ingredients = d.get("ingredients", [])
        steps = d.get("steps", [])
        if not isinstance(ingredients, list):
            ok = False
            ingredients = []
        if not isinstance(steps, list):
            ok = False
            steps = []
        fixed.append({
            "name": name,
            "reason": reason,
            "ingredients": [str(x).strip() for x in ingredients if str(x).strip()],
            "steps": [str(x).strip() for x in steps if str(x).strip()],
        })

    return ok, {"dishes": fixed}


# =============================================================================
# 对话状态（忌口持久化 + 避免重复菜）
# =============================================================================

TABOO_PREFIXES = ["不吃", "不能吃", "绝对不能吃", "过敏", "忌口", "避免", "不能加", "不吃任何"]
# 粗粒度类别扩展：用户说“海鲜过敏”时，自动扩展开
CATEGORY_EXPAND = {
    "海鲜": ["虾", "鱼", "蟹", "贝", "鱿鱼", "章鱼", "生蚝", "扇贝", "蛤蜊", "龙虾", "鲍鱼", "海参"],
    "坚果": ["花生", "杏仁", "核桃", "腰果", "榛子", "开心果", "松子"],
}

def parse_pantry(text: str) -> List[str]:
    """
    从用户输入里粗解析“冰箱里有：xxx、yyy、zzz”
    """
    # 常见句式：冰箱里有：xxx、yyy
    m = re.search(r"(?:冰箱|现有|有)\s*[:：]\s*([^\n。]+)", text)
    if not m:
        # 兜底：出现“冰箱里只有/有这些食材”
        m = re.search(r"(?:只有|有这些食材)[：: ]\s*([^\n。]+)", text)
    if not m:
        return []
    raw = m.group(1)
    parts = re.split(r"[、，,;\s]+", raw)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # 去括号内容
        p = re.sub(r"[（(].*?[）)]", "", p).strip()
        if p:
            out.append(p)
    return list(dict.fromkeys(out))

def parse_taboos(text: str) -> List[str]:
    """
    粗解析忌口/过敏：返回“词条列表”
    """
    out: List[str] = []

    # 强句式：对xxx过敏 / 不能吃xxx
    # 例：我对海鲜严重过敏，绝对不能吃任何海鲜相关的食材（包括虾、鱼、蟹等）
    # 先抓括号内 “包括 …”
    inc = re.findall(r"包括([^）\)\n]+)[）\)]", text)
    for chunk in inc:
        for p in re.split(r"[、，,和及/]+", chunk):
            p = p.strip()
            if p:
                out.append(p)

    # 再抓“不能吃/不吃/过敏/忌口/避免”后的短语
    for kw in ["不能吃", "不吃", "过敏", "忌口", "避免"]:
        for m in re.finditer(rf"{kw}([^。!\n]+)", text):
            seg = m.group(1)
            # 截断到逗号/顿号
            seg = re.split(r"[。！!\n]", seg)[0]
            for p in re.split(r"[、，,和及/]+", seg):
                p = p.strip()
                if not p:
                    continue
                # 去掉“任何/所有/相关的食材/东西”等
                p = re.sub(r"(任何|所有|相关的|食材|东西|一切)", "", p).strip()
                # 去掉前缀
                for pre in TABOO_PREFIXES:
                    if p.startswith(pre):
                        p = p[len(pre):].strip()
                p = re.sub(r"(等|等食物)$", "", p).strip()
                if p:
                    out.append(p)

    # 类别扩展
    expanded: List[str] = []
    for t in out:
        expanded.append(t)
        for cat, items in CATEGORY_EXPAND.items():
            if cat in t:
                expanded.extend(items)

    # 去重
    expanded = [x for x in expanded if x]
    return list(dict.fromkeys(expanded))


@dataclass
class ConversationState:
    pantry: List[str] = field(default_factory=list)
    taboos: List[str] = field(default_factory=list)
    goal: str = ""  # 减脂/控糖/清淡等
    used_recipe_ids: List[int] = field(default_factory=list)  # 已推荐过的 recipe_id
    last_retrieved: List[int] = field(default_factory=list)   # 上轮检索候选（便于“换一批”）


# =============================================================================
# Hybrid Retriever（SQLite FTS + FAISS）
# =============================================================================

class HybridRetriever:
    def __init__(
        self,
        sqlite_db: str,
        faiss_index: str,
        embed_backend: str = "flag",
        embed_model_name: str = "BAAI/bge-m3",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.sqlite_db = sqlite_db
        self.faiss_index_path = faiss_index
        self.device = device
        self.embed_backend = embed_backend
        self.embed_model_name = embed_model_name

        if faiss is None:
            raise RuntimeError("未安装 faiss。Windows 请 pip install faiss-cpu；Linux 可用 faiss-gpu。")

        if not os.path.exists(self.sqlite_db):
            raise FileNotFoundError(self.sqlite_db)
        if not os.path.exists(self.faiss_index_path):
            raise FileNotFoundError(self.faiss_index_path)

        self.conn = sqlite3.connect(self.sqlite_db)
        self.conn.row_factory = sqlite3.Row

        self.index = faiss.read_index(self.faiss_index_path)

        self.embedder = self._load_embedder()

    def _load_embedder(self):
        if self.embed_backend.lower() == "flag":
            if not FLAG_AVAILABLE:
                raise RuntimeError("embed_backend=flag 但未安装 FlagEmbedding。请 pip install FlagEmbedding")
            # BGEM3FlagModel 的 encode 返回 dict，我们用 dense_vecs
            return BGEM3FlagModel(self.embed_model_name, use_fp16=torch.cuda.is_available())
        else:
            if not SENTENCE_T_AVAILABLE:
                raise RuntimeError("embed_backend=st 但未安装 sentence-transformers。")
            return SentenceTransformer(self.embed_model_name, device=self.device)

    def embed_query(self, query: str) -> np.ndarray:
        if isinstance(self.embedder, BGEM3FlagModel):
            out = self.embedder.encode(
                [query],
                batch_size=1,
                max_length=256,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            vec = np.asarray(out["dense_vecs"], dtype="float32")
        else:
            vec = np.asarray(self.embedder.encode([query], convert_to_numpy=True), dtype="float32")
        vec = normalize_vec(vec)
        return vec

    def vector_search(self, query: str, top_k: int = 30) -> List[Tuple[int, float]]:
        q = self.embed_query(query)
        scores, ids = self.index.search(q, top_k)
        out = []
        for rid, sc in zip(ids[0].tolist(), scores[0].tolist()):
            if rid == -1:
                continue
            out.append((int(rid), float(sc)))
        return out

    def fts_search(self, query: str, top_k: int = 30) -> list[tuple[int, float]]:
        """
        FTS5??? query_views_fts?content_rowid=qv_id??JOIN query_views ? recipe_id?
        """
        # ????????????? MATCH ????
        q = re.sub(r"[^\w一-鿿]+", " ", query).strip()
        if not q:
            return []

        cur = self.conn.cursor()
        rows = cur.execute(
            """
            SELECT qv.recipe_id AS recipe_id, -bm25(query_views_fts) AS score
            FROM query_views_fts
            JOIN query_views AS qv ON qv.qv_id = query_views_fts.rowid
            WHERE query_views_fts MATCH ?
            ORDER BY bm25(query_views_fts)
            LIMIT ?
            """,
            (q, top_k),
        ).fetchall()
        return [(int(r['recipe_id']), float(r['score'])) for r in rows]

    def hybrid_search(
            self,
            query: str,
            top_k: int = 20,
            vec_k: int = 40,
            fts_k: int = 40,
            alpha_vec: float = 0.65,
            alpha_fts: float = 0.35,
            exclude_ids: Optional[Sequence[int]] = None,
        ) -> List[Tuple[int, float]]:
            """
            返回 (recipe_id, hybrid_score)，分数越大越相关
            """
            exclude = set(map(int, exclude_ids or []))

            vec = self.vector_search(query, top_k=vec_k)
            fts = self.fts_search(query, top_k=fts_k)

            # 归一化到 [0,1]
            def _norm(pairs: List[Tuple[int, float]]) -> Dict[int, float]:
                if not pairs:
                    return {}
                scores = np.asarray([s for _, s in pairs], dtype="float32")
                lo, hi = float(scores.min()), float(scores.max())
                if hi - lo < 1e-6:
                    return {rid: 1.0 for rid, _ in pairs}
                return {rid: float((s - lo) / (hi - lo)) for rid, s in pairs}

            v = _norm(vec)
            b = _norm(fts)

            ids = set(v.keys()) | set(b.keys())
            scored: List[Tuple[int, float]] = []
            for rid in ids:
                if rid in exclude:
                    continue
                s = alpha_vec * v.get(rid, 0.0) + alpha_fts * b.get(rid, 0.0)
                scored.append((rid, float(s)))

            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:top_k]

    def fetch_recipes(self, recipe_ids: Sequence[int]) -> List[Dict[str, Any]]:
        """
        拉回原始菜谱。字段名不一致的话在这里改。
        """
        if not recipe_ids:
            return []
        qmarks = ",".join(["?"] * len(recipe_ids))
        cur = self.conn.cursor()
        # 说明：build_rag_index_sqlite_faiss.py 的 schema 使用 recipe_id 作为主键，字段为 *_json
        rows = cur.execute(
            f"""SELECT
                    recipe_id AS id,
                    dish, name, author,
                    keywords_json, description,
                    ingredients_json, instructions_json,
                    tags_json, method, score, rag_text
                FROM recipes
                WHERE recipe_id IN ({qmarks})
            """,
            tuple(map(int, recipe_ids)),
        ).fetchall()

        # 保持输入顺序
        by_id = {int(r["id"]): r for r in rows}
        out: List[Dict[str, Any]] = []
        for rid in recipe_ids:
            r = by_id.get(int(rid))
            if r is None:
                continue
            out.append({
                "id": int(r["id"]),
                "dish": r["dish"] or "",
                "name": r["name"] or "",
                "author": r["author"] or "",
                "keywords": safe_json_loads(r["keywords_json"]) if r["keywords_json"] else [],
                "description": r["description"] or "",
                "recipeIngredient": safe_json_loads(r["ingredients_json"]) if r["ingredients_json"] else [],
                "recipeInstructions": safe_json_loads(r["instructions_json"]) if r["instructions_json"] else [],
                "tags": safe_json_loads(r["tags_json"]) if r["tags_json"] else [],
                "method": r["method"] or "",
                "score": float(r["score"] or 0.0),
                "rag_text": r["rag_text"] or "",
            })
        return out


# =============================================================================
# Reranker（可选）
# =============================================================================

class OptionalReranker:
    def __init__(self, on: bool = False, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "cuda"):
        self.on = on
        self.device = device
        self.model_name = model_name
        self.reranker = None
        if self.on:
            if not FLAG_AVAILABLE:
                print("⚠️ rerank=on 但未安装 FlagEmbedding，自动降级为 rule-based rerank。")
                self.on = False
            else:
                try:
                    self.reranker = FlagReranker(self.model_name, use_fp16=torch.cuda.is_available())
                    self.on = True
                except Exception as e:
                    print("⚠️ reranker 初始化失败，自动降级：", e)
                    self.on = False
                    self.reranker = None

    def rerank(self, query: str, recipes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not recipes:
            return recipes
        if self.on and self.reranker is not None:
            pairs = []
            for r in recipes:
                # content 用 dish/name + 食材 + 前几步
                ing = "、".join(r.get("recipeIngredient", [])[:12])
                steps = " ".join(r.get("recipeInstructions", [])[:3])
                doc = f"{r.get('dish','')} {r.get('name','')} 食材：{ing} 做法：{steps}"
                pairs.append([query, doc])
            scores = self.reranker.compute_score(pairs)
            for r, s in zip(recipes, scores):
                r["_rerank"] = float(s)
            recipes.sort(key=lambda x: x.get("_rerank", 0.0), reverse=True)
            return recipes

        # rule-based：关键词重合 + 食材命中
        q_tokens = set(re.findall(r"[\u4e00-\u9fff]{1,4}", query))
        for r in recipes:
            doc = (r.get("dish","") + " " + r.get("name","") + " " + " ".join(r.get("keywords",[])))
            d_tokens = set(re.findall(r"[\u4e00-\u9fff]{1,4}", doc))
            overlap = len(q_tokens & d_tokens)
            r["_rerank"] = float(overlap)
        recipes.sort(key=lambda x: x.get("_rerank", 0.0), reverse=True)
        return recipes


# =============================================================================
# LLM Wrapper（生成 JSON）
# =============================================================================

class LocalChatModel:
    def __init__(self, model_path: str, device_map: str = "auto", bf16: bool = True):
        self.model_path = model_path
        torch_dtype = torch.bfloat16 if bf16 else torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=device_map,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )
        self.model.eval()

        # 小优化
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True

    @torch.inference_mode()
    def chat(self, messages: List[Dict[str, str]], max_new_tokens: int = 512, temperature: float = 0.3, top_p: float = 0.9) -> str:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([prompt], return_tensors="pt", padding=True).to(self.model.device)
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 1e-5),
            temperature=temperature,
            top_p=top_p,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        # 把 prompt 部分裁掉（简单做法：取最后一个 assistant 后面）
        # 兼容性：找最后一次出现用户最后一句的片段，不够严谨但够用
        return text[len(prompt):].strip()


# =============================================================================
# Tools（retrieve_recipes / rerank / generate_menu_json）
# =============================================================================

COMMON_CONDIMENTS = [
    "盐", "酱油", "生抽", "老抽", "醋", "料酒", "蚝油",
    "葱", "姜", "蒜", "白胡椒", "黑胡椒", "糖", "香油",
]

def recipe_contains_taboos(recipe: Dict[str, Any], taboos: List[str]) -> bool:
    if not taboos:
        return False
    text = " ".join(recipe.get("recipeIngredient", []) + recipe.get("recipeInstructions", []))
    for t in taboos:
        if t and t in text:
            return True
    return False

def retrieve_recipes(
    retriever: HybridRetriever,
    query: str,
    taboos: List[str],
    top_k: int = 10,
    exclude_ids: Optional[Sequence[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Tool: 混合召回 + 忌口过滤 + 拉取原始菜谱
    """
    scored = retriever.hybrid_search(query, top_k=top_k, exclude_ids=exclude_ids)
    ids = [rid for rid, _ in scored]
    recs = retriever.fetch_recipes(ids)

    # 忌口过滤
    out = []
    for r in recs:
        if recipe_contains_taboos(r, taboos):
            continue
        out.append(r)
    return out

def rerank(
    reranker: OptionalReranker,
    query: str,
    recipes: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Tool: 可选 rerank
    """
    return reranker.rerank(query, recipes)

def generate_menu_json(
    llm: LocalChatModel,
    user_query: str,
    state: ConversationState,
    candidates: List[Dict[str, Any]],
    scenario: str,
    n_dishes: int = 2,
    max_new_tokens: int = 700,
) -> Dict[str, Any]:
    """
    Tool: 让 LLM 参考候选菜谱，强约束输出 dishes schema
    - 我们把“可接受的补充食材”显式写进约束：常见调味料 + 最多 2 个常见蔬菜
    - 同时要求“优先使用冰箱食材”
    """
    # 给模型的 sources 尽量短（否则 0.6B 很吃力）
    src_blocks = []
    for r in candidates[:8]:
        ing = r.get("recipeIngredient", [])[:12]
        steps = r.get("recipeInstructions", [])[:6]
        src_blocks.append(
            f"[recipe_id={r['id']}] 菜名: {r.get('dish') or r.get('name')}\n"
            f"食材: {', '.join(ing)}\n"
            f"步骤: " + " / ".join(steps)
        )
    sources = "\n\n".join(src_blocks) if src_blocks else "(无检索结果)"

    pantry = "、".join(state.pantry) if state.pantry else "（未提供）"
    taboos = "、".join(state.taboos) if state.taboos else "（无）"

    system = (
        "你是一名『RAG 约束菜单助手』。\n"
        "你必须严格只输出一个 JSON 对象，不要输出 Markdown、不要输出解释、不要输出 <think>。\n"
        "顶层必须是：{\"dishes\": [ ... ]}\n"
        "每个 dish 必须包含：name, reason, ingredients, steps。\n"
        "ingredients/steps 都必须是字符串数组。\n"
        "禁止输出除 JSON 外的任何字符。"
    )

    # 允许补充：调味料 + 1~2 个常见食材（比如土豆、洋葱、番茄）
    allowed_extra = COMMON_CONDIMENTS + ["土豆", "洋葱", "番茄", "鸡蛋", "青椒", "胡萝卜", "香菇"]

    user = (
        f"【用户需求】{user_query}\n\n"
        f"【场景】{scenario}\n"
        f"【冰箱食材】{pantry}\n"
        f"【忌口/过敏】{taboos}\n"
        f"【允许补充】仅允许补充常见调味料，或最多 2 个常见便宜食材（从以下列表挑）：{', '.join(allowed_extra)}\n"
        f"【硬性规则】\n"
        f"- 严禁使用『忌口/过敏』里的食材（包括同类，如“海鲜”包含鱼虾蟹等）。\n"
        f"- 优先使用冰箱食材；补充食材要写进 ingredients 并在 reason 里说明“容易买到/少量补充”。\n"
        f"- 菜名尽量来自候选菜谱，不要生造离谱搭配。\n"
        f"- 输出 {n_dishes} 道菜（如果场景是 how_to，只输出 1 道）。\n\n"
        f"【候选菜谱（只能参考这些来选菜名/做法）】\n{sources}\n"
    )

    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    raw = llm.chat(messages, max_new_tokens=max_new_tokens, temperature=0.2, top_p=0.9)

    js = extract_json_object(raw)
    if js is None:
        # 失败则强制修复一次
        fix_system = system
        fix_user = (
            "你刚才的输出不符合要求。请只输出一个 JSON 对象，顶层必须是 {\"dishes\": [...]}。\n"
            "不要包含任何其它字符。现在把你要给用户的最终 JSON 输出出来。"
        )
        raw2 = llm.chat([{"role":"system","content":fix_system},{"role":"user","content":fix_user + "\n\n原输出:\n" + raw}],
                        max_new_tokens=400, temperature=0.0, top_p=1.0)
        js = extract_json_object(raw2)

    if js is None:
        # 最终兜底：不用 LLM，直接用候选菜谱拼一个（保证可用）
        dishes = []
        for r in candidates[:n_dishes]:
            dishes.append({
                "name": r.get("dish") or r.get("name") or "未知菜名",
                "reason": "来自检索到的菜谱，优先使用冰箱食材，可少量补充常见调味料。",
                "ingredients": [x for x in r.get("recipeIngredient", [])[:10]],
                "steps": [x for x in r.get("recipeInstructions", [])[:6]],
            })
        return {"dishes": dishes}

    try:
        obj = safe_json_loads(js)
    except Exception:
        return {"dishes": []}

    _, fixed = ensure_dishes_schema(obj)
    # 场景=how_to 时强制只留 1 道
    if scenario == "how_to" and len(fixed["dishes"]) > 1:
        fixed["dishes"] = fixed["dishes"][:1]
    return fixed


# =============================================================================
# Agent Orchestrator（状态机 + 多场景）
# =============================================================================

def detect_scenario(user_text: str) -> str:
    t = user_text
    if any(k in t for k in ["怎么做", "做法", "步骤", "教程"]):
        return "how_to"
    if any(k in t for k in ["减脂", "低脂", "少油", "少盐", "控糖", "清淡"]):
        return "health"
    if any(k in t for k in ["三天", "一周", "计划", "规划"]):
        return "plan_days"
    if any(k in t for k in ["晚餐", "菜单", "今天吃什么", "推荐"]):
        return "today_menu"
    return "today_menu"

def build_retrieval_query(user_text: str, state: ConversationState, scenario: str) -> str:
    # 让检索 query 更“可检索”：优先用菜名/食材/健康关键词
    pantry = " ".join(state.pantry[:6])
    taboo_hint = ""  # 忌口不放进 query，避免误召回
    if scenario == "how_to":
        # 用户常见：“土豆烧牛肉怎么做” -> 直接用原句
        return user_text.strip()
    if scenario == "health":
        return f"{user_text.strip()} {pantry} 少油 少盐"
    # ingredient / menu 类：用食材拼
    return f"{pantry} 家常菜 {user_text.strip()}".strip()

def user_wants_new_menu(user_text: str) -> bool:
    return any(k in user_text for k in ["换一批", "换一换", "不满意", "再来", "其他", "明天", "第二天", "后天"])

class RagMenuAgent:
    def __init__(
        self,
        llm: LocalChatModel,
        retriever: HybridRetriever,
        reranker: OptionalReranker,
        ask_taboo_first: bool = True,
    ):
        self.llm = llm
        self.retriever = retriever
        self.reranker = reranker
        self.state = ConversationState()
        self.ask_taboo_first = ask_taboo_first
        self._asked_taboo = False

    def update_state_from_user(self, user_text: str):
        pantry = parse_pantry(user_text)
        if pantry:
            # 用户新一轮给了冰箱 -> 覆盖
            self.state.pantry = pantry

        taboos = parse_taboos(user_text)
        if taboos:
            # 合并去重
            merged = list(dict.fromkeys(self.state.taboos + taboos))
            self.state.taboos = merged

        # 目标
        if any(k in user_text for k in ["减脂", "低脂", "少油", "少盐", "控糖", "清淡"]):
            self.state.goal = user_text

    def maybe_ask_taboo(self) -> Optional[str]:
        if not self.ask_taboo_first:
            return None
        if self._asked_taboo:
            return None
        # 有冰箱但没忌口 -> 先问一句
        if self.state.pantry and not self.state.taboos:
            self._asked_taboo = True
            return "你有忌口/过敏/不吃的食材吗？比如海鲜、花生、牛奶等。回复我一句即可，然后我再给你出菜单。"
        return None

    def run_one_turn(self, user_text: str) -> str:
        self.update_state_from_user(user_text)

        q = self.maybe_ask_taboo()
        if q is not None:
            return q

        scenario = detect_scenario(user_text)
        query = build_retrieval_query(user_text, self.state, scenario)

        exclude = []
        if user_wants_new_menu(user_text):
            exclude = self.state.used_recipe_ids[-50:]  # 避免最近重复
        # Tool call 1: retrieve
        cands = retrieve_recipes(
            self.retriever,
            query=query,
            taboos=self.state.taboos,
            top_k=12,
            exclude_ids=exclude,
        )

        # Tool call 2: rerank (optional)
        cands = rerank(self.reranker, query, cands)

        # 如果召回太少：放宽 query（不加 user_text，只用 pantry）
        if len(cands) < 3 and self.state.pantry:
            query2 = " ".join(self.state.pantry[:6]) + " 家常菜"
            cands2 = retrieve_recipes(self.retriever, query=query2, taboos=self.state.taboos, top_k=20, exclude_ids=exclude)
            cands2 = rerank(self.reranker, query2, cands2)
            # 合并去重
            seen = set()
            merged = []
            for r in cands + cands2:
                if r["id"] in seen:
                    continue
                seen.add(r["id"])
                merged.append(r)
            cands = merged

        # Tool call 3: generate_menu_json
        n_dishes = 1 if scenario == "how_to" else 2
        menu = generate_menu_json(
            self.llm,
            user_query=user_text,
            state=self.state,
            candidates=cands,
            scenario=scenario,
            n_dishes=n_dishes,
        )

        # 记录使用过的 recipe_id（从菜名反查不可靠，所以用候选前 N 个作为近似）
        # 更稳：把 menu 的菜名映射到候选 dish/name；这里做轻量匹配
        used_now = []
        for d in menu.get("dishes", []):
            nm = d.get("name","")
            for r in cands[:20]:
                if nm and (nm == r.get("dish") or nm == r.get("name")):
                    used_now.append(r["id"])
                    break

        if used_now:
            self.state.used_recipe_ids.extend(used_now)
        self.state.last_retrieved = [r["id"] for r in cands[:50]]

        return json_dumps(menu)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default=r"E:\Agentic recipe\Qwen3-0.6B", help="本地 Qwen3-0.6B(-Instruct) 路径或 HF 名称")
    p.add_argument("--sqlite_db", type=str, default=r"E:\Agentic recipe\src\agentic_recipe\RAG\rag_out\rag.db", help="SQLite DB 路径（含 recipes + recipes_fts）")
    p.add_argument("--faiss_index", type=str, default=r"E:\Agentic recipe\src\agentic_recipe\RAG\rag_out\qv_faiss.index", help="FAISS index 路径")
    p.add_argument("--embed_backend", type=str, default="flag", choices=["flag", "st"], help="embedding 后端：flag 或 st")
    p.add_argument("--embed_model", type=str, default="BAAI/bge-m3")
    p.add_argument("--rerank", type=str, default="on", choices=["on", "off"])
    p.add_argument("--rerank_model", type=str, default="BAAI/bge-reranker-v2-m3")
    p.add_argument("--ask_taboo_first", action="store_true", help="有冰箱但没忌口时先追问一轮")
    return p.parse_args()

def main():
    args = parse_args()

    llm = LocalChatModel(args.model_path, device_map="auto", bf16=True)

    retriever = HybridRetriever(
        sqlite_db=args.sqlite_db,
        faiss_index=args.faiss_index,
        embed_backend=args.embed_backend,
        embed_model_name=args.embed_model,
    )

    reranker = OptionalReranker(
        on=(args.rerank == "on"),
        model_name=args.rerank_model,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    agent = RagMenuAgent(llm, retriever, reranker, ask_taboo_first=args.ask_taboo_first)

    print("✅ RAG 菜单 Agent 已启动。输入你的问题（Ctrl+C 退出）。")
    while True:
        try:
            user = input("\nUser> ").strip()
        except KeyboardInterrupt:
            print("\nbye.")
            break
        if not user:
            continue
        ans = agent.run_one_turn(user)
        print("\nAssistant>\n" + ans)

if __name__ == "__main__":
    main()
