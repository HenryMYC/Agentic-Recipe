#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RAG 约束菜单 Agent（四层设计：Rule Gate -> LLM Router -> Tool Exec -> Generator）

特点
- 不再靠“关键词命中就直接出菜”，而是：
  1) 规则门：拦截寒暄/感谢/退出等，避免误触发做菜
  2) LLM Router：用 Qwen3-0.6B 做意图识别 + 槽位抽取（pantry / taboos / goal / dish）
  3) 工具层：retrieve_recipes（向量+FTS 混合召回）/ rerank（可选）
  4) 生成层：generate_menu_json 强约束输出 {"dishes":[...]}，并把“忌口/过敏”写入对话状态

运行示例（Windows PowerShell）：
  python rag_menu_agent_4layer.py ^
    --model_path "E:\Agentic recipe\Qwen3-0.6B" ^
    --rag_dir   "E:\Agentic recipe\rag_out" ^
    --embed_model "BAAI/bge-m3" ^
    --device cuda

前置（你已有）：
- rag_dir 里应包含 build_rag_index_sqlite_faiss.py 生成的：
  - rag.db
  - qv_faiss.index
  - qv_index_meta.json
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# --- Optional deps ---
try:
    import faiss  # type: ignore
except Exception as e:
    raise RuntimeError("需要安装 faiss-cpu（Windows）或 faiss（Linux）。") from e

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception as e:
    raise RuntimeError("需要安装 sentence-transformers 用于向量召回。") from e

try:
    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
except Exception as e:
    raise RuntimeError("需要安装 transformers/torch 用于加载 Qwen 模型。") from e


# ==========================
# JSON / 文本解析工具
# ==========================

_JSON_OBJ_RE = re.compile(r"\{[\s\S]*\}")
_JSON_ARR_RE = re.compile(r"\[[\s\S]*\]")


def extract_visible_answer(text: str) -> str:
    """
    尽量移除 <think>...</think> / ```json ...``` / ``` ... ``` 等包裹，只保留“看得见的答案”。
    注意：如果答案本身是 JSON，我们会尽量截取 JSON 部分。
    """
    if not text:
        return ""

    # 去掉 <think> ... </think>
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.I).strip()

    # 去掉代码围栏，但保留里面内容
    text = re.sub(r"```json", "```", text, flags=re.I)
    if "```" in text:
        parts = text.split("```")
        # 取最长的那段（通常是 json）
        cand = max((p.strip() for p in parts if p.strip()), key=len, default=text)
        text = cand

    return text.strip()


def extract_first_json(text: str) -> Optional[str]:
    """
    从文本中提取第一个 JSON 对象（{}）或数组（[]）。
    你现在强约束输出顶层必须是 dict，因此优先找 {}。
    """
    if not text:
        return None
    m = _JSON_OBJ_RE.search(text)
    if m:
        return m.group(0)
    m = _JSON_ARR_RE.search(text)
    if m:
        return m.group(0)
    return None


def safe_json_loads(text: str) -> Optional[Any]:
    try:
        return json.loads(text)
    except Exception:
        return None


# ==========================
# 对话状态（忌口持久化 + 去重）
# ==========================

@dataclass
class DialogueState:
    taboos: List[str] = field(default_factory=list)       # 过敏/忌口
    pantry: List[str] = field(default_factory=list)       # 冰箱已有食材
    goal: Optional[str] = None                            # 健康目标（减脂/增肌/清淡等）
    taste: Optional[str] = None                           # 口味偏好（不吃辣等）
    used_recipe_ids: set = field(default_factory=set)     # 已推荐过的 recipe_id（避免下一轮重复）
    last_dishes: List[str] = field(default_factory=list)  # 已推荐过的菜名（用于对话）
    pending_question: Optional[str] = None                # 正在追问的信息

    def update_taboos(self, items: Sequence[str]) -> None:
        for x in items:
            x = x.strip()
            if x and x not in self.taboos:
                self.taboos.append(x)

    def update_pantry(self, items: Sequence[str]) -> None:
        # 覆盖式更新：用户重新给“冰箱有哪些”，我们就替换
        cleaned = [x.strip() for x in items if x and x.strip()]
        if cleaned:
            self.pantry = cleaned

    def remember_used(self, recipe_ids: Sequence[int], dish_names: Sequence[str]) -> None:
        for rid in recipe_ids:
            self.used_recipe_ids.add(int(rid))
        for d in dish_names:
            if d and d not in self.last_dishes:
                self.last_dishes.append(d)
        # 控制历史长度
        if len(self.last_dishes) > 30:
            self.last_dishes = self.last_dishes[-30:]


# ==========================
# Layer 0: 规则门（拦截寒暄/退出）
# ==========================

_GREET_RE = re.compile(r"^(hi|hello|你好|在吗|在不在|哈喽|嗨)[！!。 ]*$", re.I)
_BYE_RE = re.compile(r"(再见|拜拜|退出|quit|exit|bye)", re.I)
_THX_RE = re.compile(r"(谢谢|感谢|thx|thanks)", re.I)

_COOKING_HINT_RE = re.compile(
    r"(菜|菜单|晚餐|午餐|早餐|做法|怎么做|食谱|菜谱|冰箱|食材|忌口|过敏|减脂|增肌|清淡|低盐|少油)",
    re.I,
)


def rule_gate(user_text: str) -> Optional[str]:
    """
    返回 None 表示放行；返回 str 表示直接回复该文本（不进 Router）。
    """
    t = user_text.strip()
    if not t:
        return "我在呢。你想做菜/配菜单还是查某道菜的做法？可以告诉我：冰箱里有哪些食材、有没有忌口/过敏。"

    if _BYE_RE.search(t):
        return "好的，下次需要做菜/配菜单/查菜谱再叫我。"

    if _THX_RE.search(t) and len(t) <= 8:
        return "不客气～如果你想我帮你配菜单，告诉我冰箱食材 + 忌口/过敏就行。"

    # 纯寒暄且没有任何做饭意图提示 → 先社交，再引导到“忌口/食材”
    if _GREET_RE.match(t) and not _COOKING_HINT_RE.search(t):
        return "你好～我可以帮你配菜单或查菜谱。先告诉我：你有没有忌口/过敏？冰箱里现在主要有哪些食材？"

    return None


# ==========================
# Layer 2: Hybrid Retriever（向量 + FTS）
# ==========================

class HybridRetriever:
    def __init__(
        self,
        rag_dir: Path,
        embed_model: str,
        device: str = "cpu",
    ) -> None:
        self.rag_dir = rag_dir
        self.db_path = rag_dir / "rag.db"
        self.faiss_path = rag_dir / "qv_faiss.index"
        self.meta_path = rag_dir / "qv_index_meta.json"

        if not self.db_path.exists():
            raise FileNotFoundError(f"找不到数据库: {self.db_path}")
        if not self.faiss_path.exists():
            raise FileNotFoundError(f"找不到 FAISS 索引: {self.faiss_path}")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"找不到 meta: {self.meta_path}")

        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row

        self.index = faiss.read_index(str(self.faiss_path))

        # meta 里主要为了检查 embed_model / dims
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.embed_model_name = embed_model or self.meta.get("embed_model", "")
        self.embedder = SentenceTransformer(self.embed_model_name, device=device)

    @staticmethod
    def _fts_query(s: str) -> str:
        """
        把 query 变成 FTS5 的 MATCH 语法：
        - 用空格拆词并 AND
        - 过滤太短 token
        """
        toks = [t.strip() for t in re.split(r"[\s,，、/]+", s) if t.strip()]
        toks = [t for t in toks if len(t) >= 2]  # 中文单字太泛
        if not toks:
            return ""
        return " AND ".join(toks)

    def vector_search(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype="float32")
        # index 是 IP + normalize_embeddings=True => cosine
        D, I = self.index.search(q_emb, top_k)  # I: qv_id
        out: List[Tuple[int, float]] = []
        for qv_id, score in zip(I[0].tolist(), D[0].tolist()):
            if qv_id < 0:
                continue
            out.append((int(qv_id), float(score)))
        return out

    def fts_search(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        q = self._fts_query(query)
        if not q:
            return []
        sql = """
        SELECT qv.qv_id as qv_id, bm25(query_views_fts) as rank
        FROM query_views_fts
        JOIN query_views qv ON qv.qv_id = query_views_fts.rowid
        WHERE query_views_fts MATCH ?
        ORDER BY rank ASC
        LIMIT ?;
        """
        rows = self.conn.execute(sql, (q, top_k)).fetchall()
        # bm25 越小越好 -> 转成越大越好
        out: List[Tuple[int, float]] = []
        for r in rows:
            rid = int(r["qv_id"])
            rank = float(r["rank"])
            out.append((rid, 1.0 / (1.0 + max(rank, 0.0))))
        return out

    def hybrid_search(
        self,
        query: str,
        view: Optional[str] = None,
        top_k: int = 12,
        vec_k: int = 40,
        fts_k: int = 40,
        alpha: float = 0.6,
        exclude_recipe_ids: Optional[set] = None,
    ) -> List[Dict[str, Any]]:
        """
        返回 query_view 级别结果（里面带 recipe_id）。
        alpha 越大越偏向向量。
        """
        vec = self.vector_search(query, top_k=vec_k)
        fts = self.fts_search(query, top_k=fts_k)

        score_map: Dict[int, float] = {}
        for qv_id, sc in vec:
            score_map[qv_id] = score_map.get(qv_id, 0.0) + alpha * sc
        for qv_id, sc in fts:
            score_map[qv_id] = score_map.get(qv_id, 0.0) + (1.0 - alpha) * sc

        if not score_map:
            return []

        # 拉取 query_views
        qv_ids = sorted(score_map.keys())
        ph = ",".join("?" for _ in qv_ids)
        sql = f"SELECT qv_id, recipe_id, dish, view, query FROM query_views WHERE qv_id IN ({ph})"
        rows = self.conn.execute(sql, qv_ids).fetchall()

        results: List[Dict[str, Any]] = []
        for r in rows:
            if view and r["view"] != view:
                continue
            recipe_id = int(r["recipe_id"])
            if exclude_recipe_ids and recipe_id in exclude_recipe_ids:
                continue
            results.append(
                {
                    "qv_id": int(r["qv_id"]),
                    "recipe_id": recipe_id,
                    "dish": r["dish"],
                    "view": r["view"],
                    "query": r["query"],
                    "score": float(score_map.get(int(r["qv_id"]), 0.0)),
                }
            )

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def fetch_recipes(self, recipe_ids: Sequence[int]) -> List[Dict[str, Any]]:
        if not recipe_ids:
            return []
        recipe_ids = [int(x) for x in recipe_ids]
        ph = ",".join("?" for _ in recipe_ids)
        sql = f"""
        SELECT recipe_id, name, dish, description, ingredients_json, steps_json, tags_json
        FROM recipes
        WHERE recipe_id IN ({ph})
        """
        rows = self.conn.execute(sql, recipe_ids).fetchall()

        out: List[Dict[str, Any]] = []
        for r in rows:
            try:
                ingredients = json.loads(r["ingredients_json"]) if r["ingredients_json"] else []
            except Exception:
                ingredients = []
            try:
                steps = json.loads(r["steps_json"]) if r["steps_json"] else []
            except Exception:
                steps = []
            try:
                tags = json.loads(r["tags_json"]) if r["tags_json"] else []
            except Exception:
                tags = []
            out.append(
                {
                    "recipe_id": int(r["recipe_id"]),
                    "name": r["name"],
                    "dish": r["dish"],
                    "description": r["description"] or "",
                    "ingredients": ingredients,
                    "steps": steps,
                    "tags": tags,
                }
            )

        # 保持输入顺序（有助于可解释）
        id2 = {x["recipe_id"]: x for x in out}
        return [id2[i] for i in recipe_ids if i in id2]


# ==========================
# Layer 1: LLM Router（Qwen3-0.6B）
# ==========================

class QwenLLM:
    def __init__(self, model_path: str, device: str = "cuda") -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 单卡推理：device_map="auto" 更方便；但 Windows 上也可用
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        self.device = device

    @torch.no_grad()
    def chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ) -> str:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        text = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return text.strip()


ROUTER_SYSTEM = """你是一个“意图识别 + 槽位抽取”的 Router。
你必须只输出一个 JSON 对象，不能输出任何解释、不能输出 Markdown、不能输出<think>。

可选 intent：
- chitchat: 寒暄/闲聊/感谢/无明确做菜需求
- set_profile: 用户在补充或修改个人口味/忌口/过敏等
- menu_request: 用户要你“配菜单/推荐菜/做晚餐”
- recipe_howto: 用户问“某道菜怎么做”
- recipe_modify: 用户给现成菜谱，要求改良（少油少盐/减脂/更健康）
- followup: 用户对上一轮不满意/想换几道/想要明天(第二天)菜单
- other: 其它

你需要尽量从用户文本里提取：
- taboos: list[str]，过敏/忌口（例如 海鲜、花生、牛奶、不能吃辣）
- pantry: list[str]，冰箱/现有食材（例如 牛肉、土豆、洋葱）
- goal: str|null，饮食目标（减脂/清淡/高蛋白等）
- dish_query: str|null，用户问的菜名（如“土豆烧牛肉”）
- ask: list[str]，如果信息缺失，给出你要追问的问题（最多2个，短句）
- needs_json: bool，是否期望最终输出严格 dishes JSON（菜单/做法场景通常为 true）

输出 JSON schema：
{
  "intent": "...",
  "taboos": [...],
  "pantry": [...],
  "goal": "... or null",
  "dish_query": "... or null",
  "ask": [...],
  "needs_json": true/false
}
"""

ROUTER_USER_TMPL = """当前对话状态：
- 已知忌口/过敏：{taboos}
- 已知冰箱食材：{pantry}
- 已知饮食目标：{goal}
- 已推荐过的菜：{last_dishes}

用户输入：
{user_text}
"""


def llm_router(llm: QwenLLM, state: DialogueState, user_text: str) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": ROUTER_SYSTEM},
        {
            "role": "user",
            "content": ROUTER_USER_TMPL.format(
                taboos=state.taboos,
                pantry=state.pantry,
                goal=state.goal,
                last_dishes=state.last_dishes[-8:],
                user_text=user_text.strip(),
            ),
        },
    ]
    raw = llm.chat(messages, max_new_tokens=256, temperature=0.0)
    raw2 = extract_visible_answer(raw)
    js = extract_first_json(raw2) or extract_first_json(raw)
    obj = safe_json_loads(js) if js else None
    if isinstance(obj, dict) and "intent" in obj:
        # 规范化
        obj.setdefault("taboos", [])
        obj.setdefault("pantry", [])
        obj.setdefault("goal", None)
        obj.setdefault("dish_query", None)
        obj.setdefault("ask", [])
        obj.setdefault("needs_json", True)
        return obj

    # 兜底：关键词猜测
    intent = "menu_request" if _COOKING_HINT_RE.search(user_text) else "chitchat"
    return {
        "intent": intent,
        "taboos": [],
        "pantry": [],
        "goal": None,
        "dish_query": None,
        "ask": [],
        "needs_json": intent != "chitchat",
    }


# ==========================
# Layer 3: Generator（强约束 dishes JSON）
# ==========================

GEN_SYSTEM = """你是一名家庭厨师助手。
你必须严格只输出一个 JSON 对象，顶层必须是 {"dishes":[...]}。
- 不能输出<think>，不能输出 Markdown/代码围栏。
- dishes 是一个数组；每个元素必须包含 name/reason/ingredients/steps 四个字段：
  - name: 菜名（必须从“候选菜谱”的 dish 字段中原样拷贝，不要自造新菜名）
  - reason: 1句话说明为什么适合
  - ingredients: 列表，写主要食材 + 必要调味（不需要夸张的“名贵食材”）
  - steps: 列表，3~5步，普通家庭可做

约束：
1) 必须遵守忌口/过敏：绝不能出现任何禁忌食材。
2) 优先使用冰箱食材（pantry），但允许补充少量“常见辅料/常见蔬菜”（例如 盐、酱油、葱姜蒜、食用油、胡椒、醋、番茄、鸡蛋、土豆等），不要引入昂贵或极少见食材。
3) 为避免重复：不要选择“已推荐过的菜名”。
"""

GEN_USER_TMPL = """用户需求：
{user_text}

已知信息：
- 忌口/过敏：{taboos}
- 冰箱食材：{pantry}
- 饮食目标：{goal}
- 已推荐过的菜名：{last_dishes}

候选菜谱（请只从这些菜里选，name 必须原样拷贝 dish）：
{candidates}

请输出最终 JSON：{"dishes":[...]} （只输出 JSON）"""


def format_candidates(recipes: List[Dict[str, Any]], max_n: int = 8) -> str:
    lines = []
    for r in recipes[:max_n]:
        ing = "、".join((r.get("ingredients") or [])[:10])
        steps = " / ".join((r.get("steps") or [])[:3])
        lines.append(f"- dish: {r.get('dish')} | tags: {' '.join(r.get('tags') or [])} | 食材: {ing} | 步骤示例: {steps}")
    return "\n".join(lines)


def generate_menu_json(
    llm: QwenLLM,
    state: DialogueState,
    user_text: str,
    candidate_recipes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": GEN_SYSTEM},
        {
            "role": "user",
            "content": GEN_USER_TMPL.format(
                user_text=user_text.strip(),
                taboos=state.taboos,
                pantry=state.pantry,
                goal=state.goal,
                last_dishes=state.last_dishes[-12:],
                candidates=format_candidates(candidate_recipes, max_n=10),
            ),
        },
    ]
    raw = llm.chat(messages, max_new_tokens=700, temperature=0.1, top_p=0.9)
    raw2 = extract_visible_answer(raw)
    js = extract_first_json(raw2) or extract_first_json(raw)
    obj = safe_json_loads(js) if js else None
    if isinstance(obj, dict) and "dishes" in obj:
        return obj
    # 兜底：返回空结构（避免程序崩）
    return {"dishes": []}


# ==========================
# 可选 rerank（有就用，没有就跳过）
# ==========================

class OptionalReranker:
    def __init__(self, model_name: Optional[str] = None, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.reranker = None
        if not model_name:
            return
        try:
            from FlagEmbedding import FlagReranker  # type: ignore
            self.reranker = FlagReranker(model_name, use_fp16=("cuda" in device))
        except Exception:
            self.reranker = None

    def rerank(self, query: str, recipes: List[Dict[str, Any]], top_k: int = 8) -> List[Dict[str, Any]]:
        if not self.reranker or not recipes:
            return recipes[:top_k]
        pairs = []
        for r in recipes:
            text = f"{r.get('dish','')} 食材：{'、'.join((r.get('ingredients') or [])[:12])} 步骤：{' '.join((r.get('steps') or [])[:3])}"
            pairs.append((query, text))
        scores = self.reranker.compute_score(pairs)
        scored = list(zip(recipes, scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [r for r, _ in scored[:top_k]]


# ==========================
# Agent Orchestrator
# ==========================

def parse_ingredient_list(text: str) -> List[str]:
    """
    从用户句子里粗提取“牛肉、土豆、洋葱”这种列表。
    仅用于“用户只回答了食材”时的快速解析。
    """
    # 常见写法：冰箱里有：A、B、C
    m = re.search(r"(冰箱里|食材|有|只有)[:：]\s*([^\n。！!]+)", text)
    if m:
        seg = m.group(2)
    else:
        seg = text
    parts = re.split(r"[、，,。\s]+", seg)
    out = []
    for p in parts:
        p = p.strip()
        if p and len(p) <= 10:
            out.append(p)
    # 去重保持顺序
    seen = set()
    out2 = []
    for x in out:
        if x not in seen:
            seen.add(x)
            out2.append(x)
    return out2


def parse_taboos(text: str) -> List[str]:
    # 极简：捕捉 “不吃X / 过敏X / 不能吃X / 忌口X”
    m = re.findall(r"(不吃|过敏|不能吃|忌口|不能碰)\s*([^\n，,。；;]+)", text)
    out = []
    for _, x in m:
        x = x.strip()
        if x:
            out.append(x)
    # 也处理“海鲜过敏”
    if "海鲜" in text and ("过敏" in text or "不能吃" in text):
        out.append("海鲜")
    # 去重
    seen = set()
    out2 = []
    for x in out:
        if x not in seen:
            seen.add(x)
            out2.append(x)
    return out2


def choose_view(intent: str, goal: Optional[str], user_text: str) -> str:
    if intent == "recipe_howto":
        return "how_to"
    if intent == "recipe_modify":
        return "health"
    if goal and any(k in goal for k in ["减脂", "低脂", "少油", "少盐", "控糖", "清淡", "健康"]):
        return "health"
    if re.search(r"(减脂|少油|少盐|清淡|低脂|控糖|健康)", user_text):
        return "health"
    return "ingredient"


def build_retrieval_query(state: DialogueState, user_text: str, intent: str, dish_query: Optional[str]) -> str:
    if intent == "recipe_howto" and dish_query:
        return f"{dish_query} 怎么做"
    if intent == "recipe_modify" and dish_query:
        # 改良也可以先按菜召回
        return f"{dish_query} 少油 少盐 做法"
    # menu_request / followup
    if state.pantry:
        base = " ".join(state.pantry[:10])
    else:
        base = ""
    # 让 query 更贴近 view 的“短问题”，提高召回
    if intent in ("menu_request", "followup"):
        if state.goal:
            return f"{base} {state.goal} 家常菜".strip()
        return f"{base} 家常菜".strip()
    return user_text.strip()


def agent_step(
    llm: QwenLLM,
    retriever: HybridRetriever,
    reranker: OptionalReranker,
    state: DialogueState,
    user_text: str,
) -> Tuple[str, DialogueState]:
    # 0) Rule gate
    direct = rule_gate(user_text)
    if direct is not None:
        return direct, state

    # 如果上一轮在追问（pending_question），且用户这轮只是在回答“食材/忌口”
    if state.pending_question:
        # 尝试解析补齐
        state.update_taboos(parse_taboos(user_text))
        # 如果用户给了一堆词，优先当食材
        maybe_pantry = parse_ingredient_list(user_text)
        if maybe_pantry:
            state.update_pantry(maybe_pantry)
        # 追问完成后清空
        state.pending_question = None

    # 1) LLM Router
    route = llm_router(llm, state, user_text)
    intent = route.get("intent", "other")
    taboos = route.get("taboos") or []
    pantry = route.get("pantry") or []
    goal = route.get("goal")
    dish_query = route.get("dish_query")

    # 更新状态（持久化）
    if taboos:
        state.update_taboos(taboos)
    if pantry:
        state.update_pantry(pantry)
    if goal:
        state.goal = goal

    # 2) 缺信息就追问（这里不追求最省 token，追问更稳）
    ask: List[str] = route.get("ask") or []
    # 如果用户要菜单但 pantry 为空，强制追问（避免“你好就出菜”）
    if intent in ("menu_request", "followup") and not state.pantry:
        ask = ask or ["你冰箱里现在主要有哪些食材？可以用顿号分隔，比如：牛肉、土豆、洋葱。"]
    # 如果没有忌口信息，也追问一次（你要求有“先问忌口”）
    if intent in ("menu_request", "followup", "recipe_howto", "recipe_modify") and not state.taboos:
        # 但如果用户明确说“没有忌口/不过敏”，就不追问
        if not re.search(r"(没有忌口|不过敏|不忌口|都能吃)", user_text):
            ask = (ask or []) + ["你有没有忌口/过敏（例如海鲜、花生、乳制品、不能吃辣）？如果没有可以回答“没有”。"]

    if ask:
        state.pending_question = ask[0]
        return ask[0], state

    # 3) 执行工具：retrieve -> (optional rerank) -> generate
    if intent in ("chitchat", "other"):
        return "我可以帮你配菜单或查某道菜的做法～你想做什么？如果要配菜单，告诉我冰箱食材 + 忌口/过敏。", state

    view = choose_view(intent, state.goal, user_text)
    query = build_retrieval_query(state, user_text, intent, dish_query)

    qv_hits = retriever.hybrid_search(
        query=query,
        view=view,
        top_k=12,
        vec_k=40,
        fts_k=40,
        alpha=0.65,
        exclude_recipe_ids=state.used_recipe_ids if intent in ("followup", "menu_request") else None,
    )

    if not qv_hits:
        # 兜底：降低限制再搜一次（不指定 view）
        qv_hits = retriever.hybrid_search(
            query=query,
            view=None,
            top_k=12,
            vec_k=60,
            fts_k=60,
            alpha=0.6,
            exclude_recipe_ids=state.used_recipe_ids if intent in ("followup", "menu_request") else None,
        )

    recipe_ids = []
    for h in qv_hits:
        rid = int(h["recipe_id"])
        if rid not in recipe_ids:
            recipe_ids.append(rid)
    recipes = retriever.fetch_recipes(recipe_ids)

    # rerank（可选）
    recipes = reranker.rerank(query, recipes, top_k=10)

    # 生成（强约束 JSON）
    out = generate_menu_json(llm, state, user_text, recipes)

    # 记录已使用菜谱，避免下一轮重复
    chosen_dishes = []
    chosen_recipe_ids = []
    dishes = out.get("dishes") if isinstance(out, dict) else None
    if isinstance(dishes, list):
        cand_map = {r.get("dish"): r.get("recipe_id") for r in recipes}
        for d in dishes:
            if isinstance(d, dict):
                name = d.get("name")
                if isinstance(name, str) and name:
                    chosen_dishes.append(name)
                    if name in cand_map and cand_map[name] is not None:
                        chosen_recipe_ids.append(int(cand_map[name]))
    state.remember_used(chosen_recipe_ids, chosen_dishes)

    return json.dumps(out, ensure_ascii=False), state


# ==========================
# CLI
# ==========================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", type=str, default=r"E:\Agentic recipe\Qwen3-0.6B", help="Qwen3-0.6B 模型目录（本地）")
    ap.add_argument("--rag_dir", type=str, default=r"E:\Agentic recipe\src\agentic_recipe\RAG\rag_out", help="RAG 索引输出目录（含 rag.db / qv_faiss.index）")
    ap.add_argument("--embed_model", type=str, default="BAAI/bge-m3", help="SentenceTransformer embedding 模型名/路径")
    ap.add_argument("--device", type=str, default="cuda", help="cuda/cpu")
    ap.add_argument("--rerank_model", type=str, default="", help="可选：FlagReranker 模型名（例如 BAAI/bge-reranker-v2-m3）")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    rag_dir = Path(args.rag_dir)
    llm = QwenLLM(args.model_path, device=args.device)
    retriever = HybridRetriever(rag_dir=rag_dir, embed_model=args.embed_model, device=args.device)
    reranker = OptionalReranker(model_name=(args.rerank_model or None), device=args.device)

    state = DialogueState()

    print("✅ RAG 菜单 Agent（四层）已启动。输入你的问题（Ctrl+C 退出）。\n")
    while True:
        try:
            user_text = input("User> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        reply, state = agent_step(llm, retriever, reranker, state, user_text)
        print("\nAssistant>\n" + reply + "\n")


if __name__ == "__main__":
    main()
