# src/agentic_recipe/training/train_qwen3_grpo_v2.py
"""
GRPO + LoRA (no pre-SFT) 训练脚本（多场景 prompt）
重点修复：
- JSON 结构（必须是 {"dishes":[...] }，禁止最外层 []、禁止 ``` code fence、尽量不输出 <think>）
- forbidden / fridge / health 的软/硬约束更合理（允许少量常见辅料）
- LoRA 在 GRPO 阶段从零学习（只训练 LoRA 参数）
- 可选：用冻结的 Qwen3-0.6B 当“软评分 judge”（默认关闭，单卡会明显变慢）

依赖：
  pip install -U "trl>=0.25" "transformers>=4.42" peft datasets accelerate

注意：
- GRPOConfig / GRPOTrainer 需要较新的 TRL 版本。若 ImportError，请先升级 trl。
"""

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from trl import GRPOConfig, GRPOTrainer

from peft import LoraConfig, get_peft_model


# =============================
# Reward: 通用工具
# =============================

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.S | re.I)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.S | re.I)

TABOO_PREFIXES = ["不吃", "不能吃", "不能加", "少吃", "尽量少吃", "忌", "避免", "过敏", "不能用", "不可以用"]
TABOO_HINT_WORDS = ["过敏", "忌口", "绝对不能", "不能吃", "不吃", "避免", "禁用"]

# 允许模型“合理补充”的低门槛辅料（不在冰箱也允许出现，不算严重扣分）
ALLOWED_EXTRAS = {
    "清水", "水",
    "盐", "食盐",
    "油", "食用油", "橄榄油",
    "酱油", "生抽", "老抽",
    "醋",
    "葱", "小葱", "葱花",
    "姜", "生姜",
    "蒜", "大蒜",
    "胡椒", "胡椒粉",
    "料酒",
}

# 明显“高价/名贵/不常见”的食材，出现则更大惩罚（可按你业务继续扩充）
EXPENSIVE_OR_RARE = {
    "龙虾", "鲍鱼", "海参", "鱼子酱", "松露", "燕窝", "和牛", "鹅肝",
}

def _completion_text(c: Any) -> str:
    # TRL 有时传 str，有时传 [{"content": "..."}]
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[0], dict) and "content" in c[0]:
        return c[0]["content"]
    return str(c)

def _strip_think(text: str) -> str:
    # 只去掉显示的 think 块，避免“think 里提到禁忌导致评测误判”
    return _THINK_RE.sub("", text).strip()

def _extract_json_candidate(text: str) -> Tuple[str, Dict[str, float]]:
    """
    从输出中尽力提取 JSON 字符串，并返回一些 format 诊断特征（用于 reward）
    """
    feats = {"has_fence": 0.0, "has_think": 0.0, "has_extra_text": 0.0}

    if "<think" in text.lower():
        feats["has_think"] = 1.0

    # 优先取 ```json ...``` 里的内容
    m = _FENCE_RE.search(text)
    if m:
        feats["has_fence"] = 1.0
        cand = m.group(1).strip()
        return cand, feats

    # 否则：找第一个 { 或 [，截到最后一个 } 或 ]
    s = text.strip()
    first_obj = s.find("{")
    first_arr = s.find("[")
    if first_obj == -1 and first_arr == -1:
        feats["has_extra_text"] = 1.0
        return s, feats

    if first_obj == -1:
        start = first_arr
        end = s.rfind("]")
    elif first_arr == -1:
        start = first_obj
        end = s.rfind("}")
    else:
        start = min(first_obj, first_arr)
        end = max(s.rfind("}"), s.rfind("]"))

    if end <= start:
        feats["has_extra_text"] = 1.0
        return s[start:], feats

    # 如果 start 前还有别的文字，说明不是纯 JSON
    if s[:start].strip():
        feats["has_extra_text"] = 1.0

    return s[start:end + 1].strip(), feats

def _safe_json_loads(s: str) -> Tuple[Optional[Any], bool]:
    try:
        return json.loads(s), True
    except Exception:
        return None, False

def _scenario_from_prompt(prompt: str) -> str:
    if "[任务类型=PLAN_DAYS]" in prompt:
        return "plan_days"
    if "[任务类型=TODAY_MENU]" in prompt:
        return "today_menu"
    if "[任务类型=MAKE_HEALTHIER]" in prompt:
        return "make_healthier"
    if "[任务类型=RAG_QA]" in prompt:
        return "rag_qa"
    return "unknown"

def _parse_pantry_and_taboos_from_prompt(prompt: str) -> Tuple[List[str], List[str]]:
    pantry: List[str] = []
    taboos: List[str] = []

    m = re.search(r"【冰箱现有食材】\s*(.+?)(?:\n\s*\n|【|$)", prompt, flags=re.S)
    if m:
        text = m.group(1).strip()
        parts = re.split(r"[、，,。\s]+", text)
        pantry = [p.strip() for p in parts if p.strip()]

    # 兼容你 prompt 中不同写法：饮食禁忌：xxx / 禁忌：xxx
    m2 = re.search(r"(?:饮食禁忌|禁忌|忌口)[:：](.+?)(?:[。\n]|$)", prompt)
    if m2:
        raw = m2.group(1)
        parts = re.split(r"[、，,和及/]+", raw)
        for t in parts:
            t = t.strip()
            if not t:
                continue
            for pre in TABOO_PREFIXES:
                if t.startswith(pre):
                    t = t[len(pre):]
                    break
            t = re.sub(r"(等食物|食物|等)$", "", t).strip()
            if t:
                taboos.append(t)

    # 如果 prompt 里强调“海鲜过敏”，把“鱼虾蟹贝”这种泛类也加进去（降低歧义）
    if any(w in prompt for w in TABOO_HINT_WORDS) and ("海鲜" in prompt or "海产" in prompt):
        for t in ["海鲜", "鱼", "虾", "蟹", "贝", "鱿鱼", "章鱼"]:
            if t not in taboos:
                taboos.append(t)

    return pantry, taboos

def _schema_score(obj: Any) -> float:
    """
    强化你当前评测点：
      - 顶层必须 dict 且包含 dishes
      - dishes 必须 list
      - dish 必须含 name/reason/ingredients/steps
    """
    if not isinstance(obj, dict):
        return -1.0  # 顶层是 [] 会直接杀
    if "dishes" not in obj:
        return -0.8
    dishes = obj.get("dishes")
    if not isinstance(dishes, list) or len(dishes) == 0:
        return -0.6

    ok = 0
    for d in dishes:
        if not isinstance(d, dict):
            continue
        if all(k in d for k in ["name", "reason", "ingredients", "steps"]):
            if isinstance(d["ingredients"], list) and isinstance(d["steps"], list):
                ok += 1
    ratio = ok / max(len(dishes), 1)
    # 0~1 -> 0.0~0.6
    return 0.6 * ratio

def _collect_ingredients_from_json(obj: Any) -> List[str]:
    if not isinstance(obj, dict):
        return []
    dishes = obj.get("dishes", [])
    if not isinstance(dishes, list):
        return []
    out: List[str] = []
    for d in dishes:
        if isinstance(d, dict):
            ings = d.get("ingredients", [])
            if isinstance(ings, list):
                out.extend([str(x).strip() for x in ings if str(x).strip()])
    return out

def _forbidden_score(text_for_check: str, taboos: List[str]) -> float:
    """
    禁忌：硬约束
    - 命中任一 taboo → -1.0
    - 未命中 → +0.4
    """
    if not taboos:
        return 0.0
    for t in taboos:
        if t and t in text_for_check:
            return -1.0
    return 0.4

def _fridge_score(ings: List[str], pantry: List[str]) -> float:
    """
    冰箱食材：软约束（允许少量辅料 + 少量“合理补充”）
    - 目标：主要食材来自 pantry，额外食材数量受控，不出现名贵食材
    """
    if not pantry:
        return 0.0

    pantry_set = set(pantry)
    used_pantry = 0
    extras = 0
    bad_extras = 0

    for ing in ings:
        if ing in pantry_set:
            used_pantry += 1
        elif ing in ALLOWED_EXTRAS:
            extras += 1
        else:
            extras += 1
            bad_extras += 1

    # 名贵食材一票否决式惩罚（但别太极端，给模型学习空间）
    for bad in EXPENSIVE_OR_RARE:
        if bad in ings:
            return -0.8

    ratio = used_pantry / max(len(pantry_set), 1)

    score = 0.0
    # 使用率：<0.34 轻惩罚，>=0.67 奖励
    if ratio == 0:
        score -= 0.6
    elif ratio < 0.34:
        score -= 0.2
    elif ratio < 0.67:
        score += 0.15
    else:
        score += 0.35

    # 额外食材：允许 0~3 个（含辅料），超过开始扣
    if extras <= 3:
        score += 0.15
    elif extras <= 6:
        score -= 0.05
    else:
        score -= 0.25

    # 非白名单额外食材越多越扣（鼓励“补充土豆”这种少量，不鼓励天马行空）
    score -= 0.05 * min(bad_extras, 6)

    return score

def _health_score(text_for_check: str, scenario: str) -> float:
    """
    健康场景：鼓励少油少盐、蒸煮炖、控制糖油炸
    """
    if scenario not in ("make_healthier",):
        return 0.0

    score = 0.0
    if any(k in text_for_check for k in ["少油", "少盐", "低脂", "控油", "控盐", "减脂", "热量"]):
        score += 0.2
    if any(k in text_for_check for k in ["蒸", "煮", "炖", "焯", "烤", "空气炸锅"]):
        score += 0.2
    if any(k in text_for_check for k in ["油炸", "重油", "重盐", "加糖", "甜"]):
        score -= 0.2
    return score

def _rag_score(text_for_check: str, scenario: str) -> float:
    """
    RAG_QA：鼓励“引用给定菜谱片段/根据上述菜谱”回答；没信息就说无法确定。
    """
    if scenario != "rag_qa":
        return 0.0
    score = 0.0
    if any(k in text_for_check for k in ["根据上述", "根据以上", "根据给定", "从这些菜谱", "菜谱片段"]):
        score += 0.25
    if any(k in text_for_check for k in ["无法确定", "资料中没有说明", "未给出", "看不出来"]):
        score += 0.1
    return score

def _format_penalty(raw_text: str, feats: Dict[str, float], json_ok: bool) -> float:
    """
    强约束“只输出 JSON”：
      - 有 ``` fence 扣分
      - 有 think 扣分
      - JSON 解析失败重扣
      - JSON 前后额外文字扣分
    """
    score = 0.0

    if not json_ok:
        return -1.0

    if feats.get("has_fence", 0.0) > 0:
        score -= 0.35
    if feats.get("has_think", 0.0) > 0:
        score -= 0.25
    if feats.get("has_extra_text", 0.0) > 0:
        score -= 0.15

    # 额外：如果出现三引号但没被 regex 抓住，也扣
    if "```" in raw_text:
        score -= 0.25

    return score

def _clip(x: float, lo: float = -1.0, hi: float = 2.0) -> float:
    return max(lo, min(hi, x))


# =============================
# 可选：LLM Judge（默认关闭）
# =============================

@dataclass
class Judge:
    tokenizer: Any
    model: Any
    device: torch.device

def _build_judge(model_name_or_path: str) -> Judge:
    tok = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).eval()
    return Judge(tokenizer=tok, model=m, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))

def _judge_soft_score(judge: Judge, prompt: str, completion: str, max_new_tokens: int = 24) -> float:
    """
    用冻结的模型做“软评分”（0~1）。
    注意：这会显著拖慢训练；单卡建议先不开。
    """
    # 尽量短，避免开销
    judge_prompt = (
        "你是一个严格的打分器。只输出一个 0 到 1 之间的小数。\n"
        "评分标准：输出是否是纯 JSON 且符合 {'dishes':[...]} schema；是否避免禁忌；是否主要使用冰箱食材且只补充少量常见辅料；是否符合场景需求。\n\n"
        f"[用户需求]\n{prompt}\n\n[模型输出]\n{completion}\n\n只输出分数："
    )
    inputs = judge.tokenizer(judge_prompt, return_tensors="pt", truncation=True, max_length=512).to(judge.model.device)
    with torch.no_grad():
        out = judge.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            eos_token_id=judge.tokenizer.eos_token_id,
            pad_token_id=judge.tokenizer.pad_token_id,
        )
    text = judge.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    m = re.search(r"(0(?:\.\d+)?|1(?:\.0+)?)", text)
    if not m:
        return 0.0
    try:
        return float(m.group(1))
    except Exception:
        return 0.0


# =============================
# Reward 主入口（给 TRL）
# =============================

_JUDGE: Optional[Judge] = None
_USE_JUDGE: bool = False

def recipe_reward(
    completions: List[Any],
    prompts: List[str],
    **kwargs,
) -> List[float]:
    rewards: List[float] = []
    if prompts is None:
        prompts = [""] * len(completions)

    n = min(len(completions), len(prompts))
    for i in range(n):
        raw = _completion_text(completions[i])
        prompt = prompts[i]
        scenario = _scenario_from_prompt(prompt)

        # 只在“最终输出”上做约束/检测（先 strip think）
        raw_wo_think = _strip_think(raw)

        json_str, feats = _extract_json_candidate(raw_wo_think)
        obj, json_ok = _safe_json_loads(json_str)

        # 1) schema / json 强约束（这是你当前最短板，权重最大）
        score = 0.0
        score += 1.2 * (1.0 if json_ok else -1.0)          # json parse 本身
        if json_ok:
            score += 1.0 * _schema_score(obj)             # schema（顶层必须 dict+dishes）

        # 2) format 约束：不要 fence / think / extra text
        score += _format_penalty(raw, feats, json_ok)

        # 3) forbidden / fridge / health / rag（按场景）
        pantry, taboos = _parse_pantry_and_taboos_from_prompt(prompt)
        # 检查文本尽量用“提取出的 JSON 字符串”，避免 think 误伤
        text_for_check = json_str if json_ok else raw_wo_think

        score += 1.0 * _forbidden_score(text_for_check, taboos)

        if json_ok:
            ings = _collect_ingredients_from_json(obj)
            score += 0.8 * _fridge_score(ings, pantry)
        else:
            # JSON 都解析不了时不对食材做复杂评分，避免噪声
            score += -0.1

        score += 0.6 * _health_score(text_for_check, scenario)
        score += 0.4 * _rag_score(text_for_check, scenario)

        # 4) 可选：软评分（不建议一上来开）
        if _USE_JUDGE and _JUDGE is not None:
            soft = _judge_soft_score(_JUDGE, prompt=prompt, completion=raw_wo_think)
            # 软评分仅作为“细节拉齐”，别喧宾夺主
            score += 0.3 * (2.0 * soft - 1.0)  # 0~1 -> -1~+1

        rewards.append(float(_clip(score)))

    # 补齐长度不一致的情况
    for j in range(n, len(completions)):
        raw = _completion_text(completions[j])
        rewards.append(-0.2 if not raw else 0.0)

    return rewards


# =============================
# Training
# =============================

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen3-0.6B-Instruct")
    p.add_argument("--train_file", type=str, default="data/grpo_prompts_hard.jsonl")
    p.add_argument("--output_dir", type=str, default="outputs/qwen3_grpo_lora")

    # 训练速度核心：num_generations & max_completion_length
    p.add_argument("--per_device_train_batch_size", type=int, default=8)
    p.add_argument("--gradient_accumulation_steps", type=int, default=2)
    p.add_argument("--num_train_epochs", type=float, default=1.0)
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--warmup_ratio", type=float, default=0.03)

    p.add_argument("--num_generations", type=int, default=2)
    p.add_argument("--max_prompt_length", type=int, default=512)
    p.add_argument("--max_completion_length", type=int, default=256)

    # LoRA：从零学习
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument(
        "--lora_target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="逗号分隔。Qwen 系一般用这几个；如报层名不匹配，再调。",
    )

    # 软评分 judge（默认关闭）
    p.add_argument("--use_llm_judge", action="store_true")
    p.add_argument("--judge_model_name_or_path", type=str, default="Qwen/Qwen3-0.6B-Instruct")

    return p.parse_args()

def main():
    global _JUDGE, _USE_JUDGE

    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ========== 1) 数据 ==========
    dataset = load_dataset("json", data_files=args.train_file, split="train").shuffle(seed=42)
    eval_size = min(100, len(dataset) // 10)
    eval_dataset = dataset.select(range(eval_size))
    train_dataset = dataset.select(range(eval_size, len(dataset)))
    print(f"📊 train={len(train_dataset)} eval={len(eval_dataset)}")

    # ========== 2) tokenizer ==========
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # ========== 3) base model ==========
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    # ========== 4) LoRA ==========
    target_modules = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

    # 两种写法都兼容：优先用 TRL 的 peft_config（更省事），不支持就手动 wrap
    model_for_trainer = base_model
    use_trl_peft = True

    # ========== 5) 可选 judge ==========
    _USE_JUDGE = bool(args.use_llm_judge)
    if _USE_JUDGE:
        print(f"🧪 启用 LLM Judge: {args.judge_model_name_or_path}（会明显变慢）")
        _JUDGE = _build_judge(args.judge_model_name_or_path)

    # ========== 6) GRPOConfig ==========
    training_args = GRPOConfig(
        output_dir=args.output_dir,
        bf16=True,
        remove_unused_columns=False,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_steps=200,
        save_total_limit=3,
        report_to=["none"],
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
    )

    # ========== 7) Trainer ==========
    print("🏋️ 构建 GRPOTrainer ...")
    try:
        trainer = GRPOTrainer(
            model=model_for_trainer,
            processing_class=tokenizer,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            reward_funcs=[recipe_reward],
            peft_config=peft_config,   # ✅ TRL 新版本支持：自动创建 LoRA，仅训练 adapter
        )
    except TypeError:
        # 旧版 TRL 不支持 peft_config → 手动 wrap
        use_trl_peft = False
        print("⚠️ 你的 TRL 版本不支持 GRPOTrainer(peft_config=...)，改为手动 get_peft_model。")
        model_for_trainer = get_peft_model(base_model, peft_config)
        model_for_trainer.print_trainable_parameters()
        trainer = GRPOTrainer(
            model=model_for_trainer,
            processing_class=tokenizer,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            reward_funcs=[recipe_reward],
        )

    # ========== 8) Train ==========
    print("🔥 开始训练 ...")
    trainer.train()

    # ========== 9) Save ==========
    # peft 情况：只保存 adapter（最实用）
    print("💾 保存到：", args.output_dir)
    if use_trl_peft:
        # TRL 内部创建的是 PeftModel，trainer.save_model 也会保存
        trainer.save_model(args.output_dir)
    else:
        trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("✅ Done.")


if __name__ == "__main__":
    main()
