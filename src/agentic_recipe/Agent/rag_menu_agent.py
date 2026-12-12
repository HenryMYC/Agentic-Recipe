# rag_menu_agent.py
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import faiss
import numpy as np
# embedding + rerank
from FlagEmbedding import BGEM3FlagModel, FlagReranker
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM


# ==== 一些路径按你的工程结构改一下 ====
INDEX_PATH = Path(r"E:\Agentic recipe\src\agentic_recipe\RAG\recipes_faiss.index")
META_PATH = Path(r"E:\Agentic recipe\src\agentic_recipe\RAG\recipes_meta.jsonl")
FRIDGE_VOCAB_PATH = Path(r"E:\Agentic recipe\fridge_ingredient_vocab_clean.txt")

EMB_MODEL_NAME = "BAAI/bge-m3"
QWEN_MODEL_PATH = r"E:\Agentic recipe\Qwen3-0.6B"   # 或者你本地的路径

# 允许“默认可以有”的调味料，即便不在冰箱清单里也不算违规
BASIC_SEASONINGS = {"盐", "食用油", "酱油", "生抽", "老抽", "料酒", "白胡椒", "黑胡椒",
                    "糖", "鸡精", "味精", "葱", "姜", "蒜"}


@dataclass
class MenuRequest:
    fridge_text: str                 # 原始用户输入：冰箱里有什么
    diet_goal: Optional[str] = None  # 减脂 / 增肌 / 清淡 / 家常 等
    taboos: Optional[List[str]] = None  # 忌口食材
    n_dishes: int = 3


@dataclass
class RecipeMeta:
    rec_id: int
    name: str
    ingredients: List[str]
    steps: List[str]
    tags: List[str]


# ========= 工具：加载词表 & 菜谱 meta =========

def load_fridge_vocab(path: Path) -> List[str]:
    """词表文件格式：食材  频次   → 只取第一列即可"""
    vocab = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            part = line.strip().split()
            if not part:
                continue
            vocab.append(part[0])
    return vocab


def load_recipe_meta(path: Path) -> List[RecipeMeta]:
    metas = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            metas.append(
                RecipeMeta(
                    rec_id=obj["rec_id"],
                    name=obj["name"],
                    ingredients=obj.get("ingredients", []),
                    steps=obj.get("steps", []),
                    tags=obj.get("tags", []),
                )
            )
    return metas


# ========= 1. 解析冰箱食材 / 忌口 =========

def parse_fridge_ingredients(fridge_text: str, vocab: List[str]) -> List[str]:
    """
    粗暴做法：遍历词表，看哪些出现在用户输入里。
    也可以后面再迭代成更智能的抽取。
    """
    found = []
    for ing in vocab:
        if ing and ing in fridge_text:
            found.append(ing)
    # 去重保持顺序
    seen = set()
    result = []
    for x in found:
        if x not in seen:
            seen.add(x)
            result.append(x)
    return result


# ========= 2. 菜谱打分（约束：尽量用冰箱食材 + 不触犯忌口） =========

def score_recipe(
    rec: RecipeMeta,
    sim_score: float,
    fridge_ings: List[str],
    taboos: Optional[List[str]] = None,
) -> float:
    """
    总分 = w1 * 相似度 + w2 * 食材覆盖度 - w3 * 额外食材惩罚 - w4 * 忌口惩罚
    所有菜谱都是真实知识库里的 → 不会出现乱起名字那种幻觉，
    但我们希望：
      - 优先使用冰箱里的东西
      - 不要大量使用冰箱外的主料
      - 严格避开忌口
    """
    fridge_set = set(fridge_ings)
    ing_set = set(rec.ingredients)

    # 冰箱覆盖率：冰箱里有的食材占菜谱食材的比例
    if ing_set:
        covered = len(ing_set & fridge_set) / len(ing_set)
    else:
        covered = 0.0

    # 统计“需要额外准备”的食材数（去掉基础调味料）
    extra_ings = [x for x in ing_set - fridge_set if x not in BASIC_SEASONINGS]
    extra_penalty = len(extra_ings)

    # 忌口惩罚
    taboo_penalty = 0.0
    if taboos:
        taboo_set = set(taboos)
        if ing_set & taboo_set:
            taboo_penalty = 5.0   # 很大一个惩罚

    # 简单加权，可以自己调
    w_sim = 1.0
    w_cover = 1.5
    w_extra = 0.8
    w_taboo = 1.0

    score = (
        w_sim * sim_score
        + w_cover * covered
        - w_extra * extra_penalty
        - w_taboo * taboo_penalty
    )
    return score


# ========= explain JSON 结构化 =========

def parse_explanation_to_json(text: str) -> Optional[Dict]:
    """
    将 LLM 输出中包含的 JSON code block 拦截出来，解析为 Python dict，
    便于 json.dump 分行显示。若失败返回 None。
    """
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("</think>"):
        cleaned = cleaned[len("</think>") :].strip()
    cleaned = cleaned.replace("```json", "```")
    cleaned = cleaned.replace("```", "")
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


# ========= 3. Agent 主体 =========

class RagMenuAgent:
    def __init__(
        self,
        index_path: Path = INDEX_PATH,
        meta_path: Path = META_PATH,
        vocab_path: Path = FRIDGE_VOCAB_PATH,
    ):
        # 加载向量索引 & meta
        self.index = faiss.read_index(str(index_path))
        self.metas = load_recipe_meta(meta_path)

        # embedding 模型
        self.emb_model = BGEM3FlagModel(EMB_MODEL_NAME, use_fp16=True)

        # 冰箱词表
        self.fridge_vocab = load_fridge_vocab(vocab_path)

        # Qwen 用来写解释 / 文案（可选）
        self.tok = AutoTokenizer.from_pretrained(QWEN_MODEL_PATH, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL_PATH,
            device_map="auto",
            trust_remote_code=True,
        )

    # --- 内部：检索 ---
    def _build_query_text(self, fridge_ings: List[str], diet_goal: Optional[str]) -> str:
        ing_text = "、".join(fridge_ings) if fridge_ings else ""
        if diet_goal:
            return f"冰箱食材：{ing_text}；目标：{diet_goal} 晚餐菜谱"
        else:
            return f"冰箱食材：{ing_text} 的家常菜谱"

    def retrieve_candidates(
        self,
        fridge_ings: List[str],
        diet_goal: Optional[str],
        top_k: int = 50,
    ) -> List[Tuple[RecipeMeta, float]]:
        query = self._build_query_text(fridge_ings, diet_goal)
        out = self.emb_model.encode(
            [query],
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        q_emb = np.asarray(out["dense_vecs"], dtype="float32")
        faiss.normalize_L2(q_emb)
        sims, idxs = self.index.search(q_emb, top_k)  # (1, top_k)
        sims = sims[0]
        idxs = idxs[0]
        results = []
        for sim, idx in zip(sims, idxs):
            if idx < 0:
                continue
            rec = self.metas[idx]
            results.append((rec, float(sim)))
        return results

    # --- 内部：LLM 生成解释（可选） ---
    def _llm_explain_choice(
        self,
        fridge_ings: List[str],
        diet_goal: Optional[str],
        chosen_recipes: List[RecipeMeta],
    ) -> str:
        """不强制需要，主要用来生成自然语言解释。"""
        dishes_str = "\n".join(
            f"- {r.name}（主要食材：{'、'.join(r.ingredients[:4])}）" for r in chosen_recipes
        )
        fridge_str = "、".join(fridge_ings) if fridge_ings else "（未指定）"
        goal_str = diet_goal or "家常"

        prompt = f"""你是一个懂营养的家庭厨师助手。

现在冰箱里有：{fridge_str}
饮食目标：{goal_str}

系统已经帮用户从菜谱知识库中选出了下面这些菜：
{dishes_str}

请根据知识库推荐的菜规划用户的菜单：
1. 只能基于【给定菜谱】进行推荐，不允许编造新菜名或新搭配。
2. 将每道菜的食材分别填入对应dish的ingredients列表。
3. 将每道菜的制作步骤分别填入对应dish的steps列表。

请用中文回答。
"""
        base_system = (
            "你是一个智能菜谱助手，擅长根据【冰箱现有食材】和【健康/口味需求】"
            "规划菜谱，并严格按以下 JSON 结构回答：\n"
            "{\n"
            '  "dishes": [\n'
            "    {\n"
            '      "name": "菜名",\n'
            '      "reason": "推荐理由",\n'
            '      "ingredients": ["食材1", "食材2", ...],\n'
            '      "steps": ["步骤1", "步骤2", ...]\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "不要输出多余说明，不要使用 Markdown，不要包含```。"
        )
        messages = [
            {"role": "system", "content": base_system},
            {"role": "user", "content": prompt},
        ]
        input_ids = self.tok.apply_chat_template(
            messages, add_special_tokens=True, return_tensors="pt"
        ).to(self.model.device)

        out = self.model.generate(
            input_ids,
            max_new_tokens=2048,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
        text = self.tok.decode(out[0], skip_special_tokens=True)
        # 简单截掉 prompt 部分
        return text.split(prompt)[-1].strip()

    # --- 对外：生成菜单 ---
    def make_menu(self, req: MenuRequest) -> Dict:
        # 1) 解析冰箱食材
        fridge_ings = parse_fridge_ingredients(req.fridge_text, self.fridge_vocab)
        taboos = req.taboos or []

        # 2) 检索候选菜谱
        cand = self.retrieve_candidates(fridge_ings, req.diet_goal, top_k=20)

        # 3) 打分 + 排序
        scored: List[Tuple[RecipeMeta, float]] = []
        for rec, sim in cand:
            s = score_recipe(rec, sim, fridge_ings, taboos)
            scored.append((rec, s))

        scored.sort(key=lambda x: x[1], reverse=True)

        # 4) 选出前 N 道（可适当过滤掉得分特别低的）
        chosen = []
        for rec, score in scored:
            if len(chosen) >= req.n_dishes:
                break
            if score < -2.0:  # 太差的直接丢弃
                continue
            chosen.append(rec)

        # 5) 生成自然语言解释（可选），并尝试解析其中的 JSON 便于易读输出
        explanation_raw = self._llm_explain_choice(fridge_ings, req.diet_goal, chosen)
        explanation_parsed = parse_explanation_to_json(explanation_raw)

        # 6) 结构化 JSON 输出 —— 注意：菜名 / 用料 / 步骤都直接来自知识库，不让模型乱造
        dishes_json = []
        for rec in chosen:
            dishes_json.append(
                {
                    "name": rec.name,
                    "ingredients": rec.ingredients,
                    "steps": rec.steps,
                }
            )

        result = {
            "meta": {
                "fridge_ingredients": fridge_ings,
                "diet_goal": req.diet_goal,
                "taboos": taboos,
            },
            "dishes": dishes_json,
            "explanation": explanation_parsed if explanation_parsed is not None else explanation_raw,
        }
        if explanation_parsed is not None:
            result["explanation_raw"] = explanation_raw
        return result


# ========= 简单测试 =========

if __name__ == "__main__":
    agent = RagMenuAgent()

    req = MenuRequest(
        fridge_text="冰箱里有鸡胸肉、西兰花、蘑菇、胡萝卜和米饭",
        diet_goal="减脂",
        taboos=["花生"],
        n_dishes=3,
    )
    menu = agent.make_menu(req)
    print(json.dumps(menu, ensure_ascii=False, indent=2))

    project_root = Path(__file__).resolve().parent.parent.parent
    out_dir = project_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rag_menu_output.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(menu, f, ensure_ascii=False, indent=2)
    print(f"æŽ¨èç»“æžœå·²å†™å…¥ï¼š{out_path}")
