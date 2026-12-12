# menu_agent_app.py
import argparse
import json
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from peft import PeftModel
except Exception:
    PeftModel = None

# ---------- Optional RAG deps ----------
FAISS_OK = True
try:
    import faiss  # pip install faiss-cpu
except Exception:
    FAISS_OK = False

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

# Optional rerank
RERANK_OK = True
try:
    from FlagEmbedding import FlagReranker
except Exception:
    RERANK_OK = False


# =========================
# 1) 会话状态（上下文工程）
# =========================
@dataclass
class UserProfile:
    taboos: List[str] = None       # 过敏/不吃
    preferences: List[str] = None  # 口味偏好
    goal: str = ""                 # 例如：清淡/减脂/增肌
    household: str = ""            # 例如：两口之家/有老人小孩
    budget: str = "normal"         # normal/cheap/premium

    def __post_init__(self):
        self.taboos = self.taboos or []
        self.preferences = self.preferences or []


@dataclass
class SessionState:
    profile: UserProfile
    history: List[Dict[str, str]]  # [{"role":"user/assistant","content":...}]
    fridge: List[str]              # 当前冰箱食材（可由用户多轮更新）

    def __post_init__(self):
        self.history = self.history or []
        self.fridge = self.fridge or []


STATE_PATH = Path("session_state.json")


def load_state() -> SessionState:
    if STATE_PATH.exists():
        obj = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        prof = UserProfile(**obj.get("profile", {}))
        return SessionState(profile=prof, history=obj.get("history", []), fridge=obj.get("fridge", []))
    return SessionState(profile=UserProfile(), history=[], fridge=[])


def save_state(state: SessionState):
    STATE_PATH.write_text(json.dumps({
        "profile": asdict(state.profile),
        "history": state.history[-20:],  # 只保留最近 20 轮
        "fridge": state.fridge,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_list_from_text(text: str) -> List[str]:
    """
    很宽松的切分：适合用户回答“我不吃花生、海鲜，过敏虾蟹”这种。
    """
    text = text.strip()
    text = re.sub(r"[。！？!?\n]", " ", text)
    parts = re.split(r"[、，,;；\s]+", text)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # 去掉常见前缀
        p = re.sub(r"^(不吃|不能吃|过敏|忌口|避免|不喜欢)\s*", "", p)
        p = p.strip()
        if p and p not in out:
            out.append(p)
    return out


def ensure_profile_questions(state: SessionState):
    """
    启动时做“上下文工程”：先问忌口，然后持久化到 session_state.json。
    """
    if not state.profile.taboos:
        ans = input("👋 先确认一下：你有忌口/过敏吗？（没有就回“无”）\n> ").strip()
        if ans and ans != "无" and ans.lower() != "none":
            state.profile.taboos = parse_list_from_text(ans)
        save_state(state)

    if not state.profile.goal:
        ans = input("🍽️ 你的整体饮食目标是什么？（如：清淡/减脂/增肌/均衡；不知道就回“均衡”）\n> ").strip()
        state.profile.goal = ans if ans else "均衡"
        save_state(state)


# =========================
# 2) RAG：检索 +（可选）rerank
# =========================
class RecipeRAG:
    def __init__(
        self,
        index_path: str,
        meta_path: str,
        embed_model_name: str = "BAAI/bge-m3",
        rerank_model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cuda",
    ):
        self.index_path = Path(index_path)
        self.meta_path = Path(meta_path)
        self.device = device

        self.index = None
        self.meta = []
        self.embedder = None
        self.reranker = None

        if FAISS_OK and self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))

        if self.meta_path.exists():
            with self.meta_path.open("r", encoding="utf-8") as f:
                for line in f:
                    try:
                        self.meta.append(json.loads(line))
                    except Exception:
                        pass

        if SentenceTransformer is not None:
            self.embedder = SentenceTransformer(embed_model_name, device=device)

        if RERANK_OK:
            # FlagReranker 支持 cpu/cuda；cuda 更快
            try:
                self.reranker = FlagReranker(rerank_model_name, use_fp16=(device.startswith("cuda")))
            except Exception:
                self.reranker = None

    def _embed(self, text: str):
        if self.embedder is None:
            raise RuntimeError("sentence-transformers 未安装，无法做 embedding。")
        v = self.embedder.encode([text], normalize_embeddings=True)
        return v.astype("float32")

    def search(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """
        返回 meta 列表，包含 rec_id/name/ingredients/steps/tags 等。
        """
        if self.index is None:
            # 降级：没有 faiss 就粗暴做字符串召回（不推荐，但能跑通）
            scored = []
            for m in self.meta:
                text = (m.get("name", "") + " " + " ".join(m.get("ingredients", [])) + " " + " ".join(m.get("tags", [])))
                s = 1.0 if query in text else 0.0
                if s > 0:
                    scored.append((s, m))
            scored.sort(key=lambda x: -x[0])
            return [m for _, m in scored[:top_k]]

        qv = self._embed(query)
        D, I = self.index.search(qv, top_k)
        out = []
        for idx in I[0].tolist():
            if 0 <= idx < len(self.meta):
                out.append(self.meta[idx])
        return out

    def rerank(self, query: str, cands: List[Dict[str, Any]], top_k: int = 8) -> List[Dict[str, Any]]:
        if not cands:
            return []
        if self.reranker is None:
            return cands[:top_k]

        pairs = []
        for c in cands:
            doc = f"{c.get('name','')} 食材：{'、'.join(c.get('ingredients',[]))} 做法：{' '.join(c.get('steps',[])[:3])}"
            pairs.append([query, doc])

        scores = self.reranker.compute_score(pairs)
        scored = list(zip(scores, cands))
        scored.sort(key=lambda x: -x[0])
        return [c for _, c in scored[:top_k]]


# =========================
# 3) LLM：本地 Qwen3（可挂 LoRA）
# =========================
class LocalQwen:
    def __init__(self, model_path: str, lora_path: Optional[str] = None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )

        if lora_path:
            if PeftModel is None:
                raise RuntimeError("peft 未安装，无法加载 LoRA。")
            self.model = PeftModel.from_pretrained(self.model, lora_path)

        self.model.eval()

    @torch.no_grad()
    def chat(self, messages: List[Dict[str, str]], max_new_tokens=2048, temperature=0.2) -> str:
        # Qwen 系列一般有 chat_template
        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        else:
            # fallback：拼接
            prompt = ""
            for m in messages:
                prompt += f"{m['role'].upper()}: {m['content']}\n"
            prompt += "ASSISTANT:\n"
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        # 取最后一段（很粗糙但够用）
        return text[len(self.tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)) :].strip()


# =========================
# 4) 工具协议：JSON tool calling
# =========================
TOOLS_SPEC = [
    {
        "name": "get_user_profile",
        "description": "读取当前会话的用户档案（忌口/目标/偏好/家庭信息/预算/冰箱食材）。",
        "args_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "update_user_profile",
        "description": "更新用户档案：可更新 taboos/preferences/goal/household/budget/fridge（只传需要更新的字段）。",
        "args_schema": {
            "type": "object",
            "properties": {
                "taboos": {"type": "array", "items": {"type": "string"}},
                "preferences": {"type": "array", "items": {"type": "string"}},
                "goal": {"type": "string"},
                "household": {"type": "string"},
                "budget": {"type": "string"},
                "fridge": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "name": "search_recipes",
        "description": "从菜谱库检索候选菜谱（RAG），用于减少幻觉/胡乱搭配。",
        "args_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 20},
            },
            "required": ["query"],
        },
    },
    {
        "name": "rerank_recipes",
        "description": "对检索候选进行重排（可选）。",
        "args_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 8},
            },
            "required": ["query"],
        },
    },
]

def extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    """
    尽量从模型输出中抽取 JSON（兼容 fenced code/think）。
    你现在 system prompt 已经能做到几乎纯 JSON，但这里做个保险。
    """
    # 去掉 <think>...</think>
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    # 去掉 ```json ... ```
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.I)
    text = re.sub(r"\s*```$", "", text.strip())

    # 找第一个 { ... } 块
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


# =========================
# 5) 场景路由
# =========================
SCENARIOS = ["today_menu", "plan_days", "make_healthier", "rag_qa"]

def route_scenario(user_text: str) -> str:
    t = user_text
    if any(k in t for k in ["计划", "安排", "三天", "一周", "7天"]):
        return "plan_days"
    if any(k in t for k in ["改良", "更健康", "少油少盐", "减脂版", "替换做法"]):
        return "make_healthier"
    if any(k in t for k in ["为什么", "能不能", "是否可以", "怎么做", "怎么用", "区别"]):
        return "rag_qa"
    return "today_menu"


# =========================
# 6) System Prompt（策略模型只吐 JSON）
# =========================
def build_system_prompt(state: SessionState) -> str:
    profile = state.profile
    fridge = "、".join(state.fridge) if state.fridge else "（未知）"

    tool_desc = "\n".join([f"- {t['name']}: {t['description']}" for t in TOOLS_SPEC])

    return f"""
你是“菜单策略模型（Policy Model）”，必须严格遵守：

【输出格式（只能二选一）】
1) 工具调用（tool_call）：
{{
  "type": "tool_call",
  "tool_name": "search_recipes | rerank_recipes | get_user_profile | update_user_profile",
  "args": {{...}}
}}

2) 最终答案（final）：
{{
  "type": "final",
  "scenario": "today_menu | plan_days | make_healthier | rag_qa",
  "dishes": [
    {{
      "name": "...",
      "reason": "...",
      "ingredients": ["..."],
      "steps": ["..."]
    }}
  ],
  "shopping_list": ["可选补充的常见食材/调味料，少量即可"],
  "plan_reason": "一句话说明整体思路",
  "sources": ["可选：引用到的菜谱 rec_id 列表"]
}}

【硬性要求】
- 只能输出一个 JSON 对象（顶层必须是 dict），不要输出 Markdown、不要输出三引号、不要输出 <think> 或任何额外文字。
- 必须遵守用户“忌口/过敏/不吃”限制，不要在 ingredients/steps 里出现禁忌食材。
- 允许补充少量“常见调味料”（盐/酱油/葱姜蒜/醋等），也允许补充 1-2 个“普通易买食材”（如土豆/番茄），但不要推荐昂贵或罕见食材。

【当前会话上下文（必须使用）】
- 忌口/过敏：{ "、".join(profile.taboos) if profile.taboos else "无/未知" }
- 目标：{ profile.goal or "均衡" }
- 偏好：{ "、".join(profile.preferences) if profile.preferences else "无" }
- 家庭：{ profile.household or "未知" }
- 预算：{ profile.budget or "normal" }
- 冰箱食材：{ fridge }

【可用工具】
{tool_desc}

【何时调用工具】
- 当需要“更真实的菜谱/避免胡乱搭配/需要引用菜谱库”时：优先 tool_call: search_recipes，然后可选 rerank_recipes。
- 当你发现用户刚刚补充了忌口/冰箱食材等：tool_call: update_user_profile。
""".strip()


# =========================
# 7) Tools 实现
# =========================
class ToolRuntime:
    def __init__(self, state: SessionState, rag: Optional[RecipeRAG]):
        self.state = state
        self.rag = rag
        self._last_candidates: List[Dict[str, Any]] = []

    def get_user_profile(self) -> Dict[str, Any]:
        return {
            "taboos": self.state.profile.taboos,
            "preferences": self.state.profile.preferences,
            "goal": self.state.profile.goal,
            "household": self.state.profile.household,
            "budget": self.state.profile.budget,
            "fridge": self.state.fridge,
        }

    def update_user_profile(self, **kwargs) -> Dict[str, Any]:
        for k, v in kwargs.items():
            if v is None:
                continue
            if k == "taboos":
                self.state.profile.taboos = list(dict.fromkeys(v))
            elif k == "preferences":
                self.state.profile.preferences = list(dict.fromkeys(v))
            elif k == "goal":
                self.state.profile.goal = v
            elif k == "household":
                self.state.profile.household = v
            elif k == "budget":
                self.state.profile.budget = v
            elif k == "fridge":
                self.state.fridge = list(dict.fromkeys(v))
        save_state(self.state)
        return self.get_user_profile()

    def search_recipes(self, query: str, top_k: int = 20) -> Dict[str, Any]:
        if self.rag is None:
            return {"candidates": [], "note": "RAG 未启用"}
        cands = self.rag.search(query, top_k=top_k)
        self._last_candidates = cands
        return {"candidates": cands}

    def rerank_recipes(self, query: str, top_k: int = 8) -> Dict[str, Any]:
        if self.rag is None:
            return {"candidates": [], "note": "RAG 未启用"}
        cands = self._last_candidates or []
        reranked = self.rag.rerank(query, cands, top_k=top_k)
        self._last_candidates = reranked
        return {"candidates": reranked}


# =========================
# 8) 渲染层（把 JSON 变成自然语言）
# =========================
def render_final(plan: Dict[str, Any]) -> str:
    scenario = plan.get("scenario", "")
    reason = plan.get("plan_reason", "")
    dishes = plan.get("dishes", []) or []
    shopping = plan.get("shopping_list", []) or []

    lines = []
    if reason:
        lines.append(f"🧠 设计思路：{reason}")

    if scenario:
        lines.append(f"🏷️ 场景：{scenario}")

    if dishes:
        lines.append("🍽️ 菜单：")
        for i, d in enumerate(dishes, 1):
            lines.append(f"\n{i}. {d.get('name','(未命名)')}")
            if d.get("reason"):
                lines.append(f"   - 理由：{d['reason']}")
            if d.get("ingredients"):
                lines.append(f"   - 主要用料：{ '、'.join(d['ingredients']) }")
            if d.get("steps"):
                for j, s in enumerate(d["steps"], 1):
                    lines.append(f"     {j}) {s}")
    else:
        lines.append("（没有生成菜品）")

    if shopping:
        lines.append("\n🛒 可补充（可选）：" + "、".join(shopping))

    return "\n".join(lines)


# =========================
# 9) Agent Loop（工具调用 -> 最终 JSON）
# =========================
def agent_step(llm: LocalQwen, tools: ToolRuntime, state: SessionState, user_text: str) -> Dict[str, Any]:
    # 轻量：用户如果提到冰箱/忌口，直接更新（也可以交给模型 tool_call）
    if "冰箱" in user_text and any(p in user_text for p in ["有", "只有", "包括", "：", ":"]):
        # 简易抽取：冒号后面
        m = re.search(r"(冰箱.*?[:：]\s*)(.+)$", user_text)
        if m:
            fridge = parse_list_from_text(m.group(2))
            if fridge:
                tools.update_user_profile(fridge=fridge)

    if any(k in user_text for k in ["不吃", "过敏", "忌口", "不能吃", "避免"]):
        taboos = parse_list_from_text(user_text)
        if taboos:
            tools.update_user_profile(taboos=list(dict.fromkeys(tools.state.profile.taboos + taboos)))

    scenario = route_scenario(user_text)

    system = build_system_prompt(state)
    messages = [{"role": "system", "content": system}]
    # 加一点短历史（可选）
    messages += state.history[-6:]
    messages.append({"role": "user", "content": f"[用户请求]\n{user_text}\n\n[建议场景]\n{scenario}\n"})

    # 最多 3 次工具循环
    for _ in range(3):
        out = llm.chat(messages, max_new_tokens=2048, temperature=0.2)
        obj = extract_json_obj(out)
        if obj is None:
            # 兜底：强制走一次 RAG 再问
            if tools.rag is not None:
                q = f"{user_text} 目标:{state.profile.goal} 忌口:{'、'.join(state.profile.taboos)} 冰箱:{'、'.join(state.fridge)}"
                res = tools.search_recipes(query=q, top_k=20)
                messages.append({"role": "assistant", "content": json.dumps({
                    "type": "tool_result",
                    "tool_name": "search_recipes",
                    "result": res
                }, ensure_ascii=False)})
                continue
            return {"type": "final", "scenario": scenario, "dishes": [], "plan_reason": "模型输出无法解析为 JSON"}

        if obj.get("type") == "tool_call":
            tool_name = obj.get("tool_name")
            args = obj.get("args", {}) or {}
            if not hasattr(tools, tool_name):
                messages.append({"role": "assistant", "content": json.dumps({
                    "type": "tool_result",
                    "tool_name": tool_name,
                    "error": "unknown_tool"
                }, ensure_ascii=False)})
                continue

            fn = getattr(tools, tool_name)
            try:
                result = fn(**args)
            except TypeError:
                result = fn(**{k: v for k, v in args.items()})
            except Exception as e:
                result = {"error": str(e)}

            messages.append({"role": "assistant", "content": json.dumps({
                "type": "tool_result",
                "tool_name": tool_name,
                "result": result
            }, ensure_ascii=False)})
            continue

        if obj.get("type") == "final":
            if "scenario" not in obj:
                obj["scenario"] = scenario
            return obj

        # 未知类型：继续
        messages.append({"role": "assistant", "content": json.dumps({"type": "tool_result", "error": "bad_type"}, ensure_ascii=False)})

    return {"type": "final", "scenario": scenario, "dishes": [], "plan_reason": "超过最大工具调用轮次"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", type=str, default=r"E:\Agentic recipe\Qwen3-0.6B")
    ap.add_argument("--lora_path", type=str, default="")
    ap.add_argument("--rag_index", type=str, default=r"E:\Agentic recipe\src\agentic_recipe\RAG\recipes_faiss.index")
    ap.add_argument("--rag_meta", type=str, default=r"E:\Agentic recipe\src\agentic_recipe\RAG\recipes_meta.jsonl")
    ap.add_argument("--use_rag", action="store_true", help="启用 RAG（需要 index+meta 文件）")
    args = ap.parse_args()

    state = load_state()
    ensure_profile_questions(state)

    rag = None
    if args.use_rag:
        rag = RecipeRAG(args.rag_index, args.rag_meta, device=("cuda" if torch.cuda.is_available() else "cpu"))
        print("✅ RAG 已启用")
    else:
        print("⚠️ RAG 未启用（如需启用：加 --use_rag 并准备索引文件）")

    llm = LocalQwen(args.model_path, lora_path=(args.lora_path or None))
    tools = ToolRuntime(state, rag)

    print("\n🎯 菜单 Agent 已启动。输入问题（输入 exit 退出）\n")
    while True:
        user_text = input("> ").strip()
        if not user_text:
            continue
        if user_text.lower() in ["exit", "quit"]:
            break

        plan = agent_step(llm, tools, state, user_text)

        # 记录历史（保存“用户原话”和“策略 JSON”，不保存渲染文本也行）
        state.history.append({"role": "user", "content": user_text})
        state.history.append({"role": "assistant", "content": json.dumps(plan, ensure_ascii=False)})
        save_state(state)

        print("\n" + render_final(plan) + "\n")


if __name__ == "__main__":
    main()
