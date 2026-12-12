# src/agentic_recipe/training/train_qwen3_recipes_grpo_multi.py
import argparse
import json
import re
from typing import List, Any, Tuple

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

from peft import LoraConfig, get_peft_model
from trl import GRPOConfig, GRPOTrainer


# ===================== 通用小工具 =====================

# src/agentic_recipe/training/rewards_recipes_grpo.py
import re
from typing import List, Any, Tuple

TABOO_PREFIXES = ["不吃", "不能吃", "不能加", "少吃", "尽量少吃", "忌", "避免"]

def _completion_text(c: Any) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[0], dict) and "content" in c[0]:
        return c[0]["content"]
    return str(c)

def _clip(score: float, lo: float = -1.0, hi: float = 2.0) -> float:
    return max(lo, min(hi, score))

def _len_reward(text: str, low: int, high: int) -> float:
    n = len(text)
    if n <= 0:
        return -0.5
    if low <= n <= high:
        return 0.5
    if n < low:
        dist = low - n
    else:
        dist = n - high
    return max(-0.5, 0.5 - dist / max(high, 1) * 1.0)

def _parse_pantry_and_taboos_from_prompt(prompt: str) -> Tuple[List[str], List[str]]:
    pantry: List[str] = []
    taboos: List[str] = []

    m = re.search(r"【冰箱现有食材】\s*(.+?)(?:\n\s*\n|【|$)", prompt, flags=re.S)
    if m:
        text = m.group(1).strip()
        parts = re.split(r"[、，,。\s]+", text)
        pantry = [p.strip() for p in parts if p.strip()]

    m2 = re.search(r"饮食禁忌：(.+?)[。\n]", prompt)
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
            t = re.sub(r"(等食物|食物|等)$", "", t)
            t = t.strip()
            if t:
                taboos.append(t)

    return pantry, taboos

def _ingredient_usage_reward(text: str, pantry: List[str]) -> float:
    if not pantry:
        return 0.0
    used = 0
    for ing in pantry:
        if ing and ing in text:
            used += 1
    ratio = used / len(pantry)
    if ratio == 0:
        return -0.5
    if ratio < 0.3:
        return -0.1
    if ratio < 0.7:
        return 0.2
    return 0.5

def _taboo_reward(text: str, taboos: List[str]) -> float:
    if not taboos:
        return 0.0
    for t in taboos:
        if t and t in text:
            return -0.8
    return 0.3

def _scenario_from_prompt(prompt: str) -> str:
    if "[任务类型=PLAN_DAYS]" in prompt:
        return "plan_days"
    if "[任务类型=TODAY_MENU]" in prompt:
        return "today_menu"
    if "[任务类型=MAKE_HEALTHIER]" in prompt:
        return "make_healthier"
    if "[任务类型=RAG_QA]" in prompt:
        return "rag_qa"
    if "改良要点" in prompt or "改良后菜谱" in prompt:
        return "make_healthier"
    if "菜谱片段" in prompt:
        return "rag_qa"
    return "plan_days"

def _reward_plan_or_today(text: str, pantry: List[str], taboos: List[str]) -> float:
    score = 0.0

    # 结构：按天/按餐次清晰
    if ("第1天" in text or "第一天" in text or "第 1 天" in text
        or "|" in text or "早餐" in text or "晚餐" in text):
        score += 0.6

    if any(k in text for k in ["用料", "主要用料", "食材"]):
        score += 0.3
    if any(k in text for k in ["做法", "步骤"]):
        score += 0.3

    score += _len_reward(text, low=400, high=2200)
    score += _ingredient_usage_reward(text, pantry)
    score += _taboo_reward(text, taboos)

    return _clip(score)

def _reward_make_healthier(text: str) -> float:
    score = 0.0
    if "改良要点" in text:
        score += 0.4
    if any(k in text for k in ["改良后菜谱", "改良后的菜谱"]):
        score += 0.3

    if any(k in text for k in ["用料", "材料"]):
        score += 0.3
    if any(k in text for k in ["做法", "步骤"]):
        score += 0.3

    if any(k in text for k in ["更健康", "热量", "卡路里", "脂肪", "油", "糖", "盐", "清淡"]):
        score += 0.3

    score += _len_reward(text, low=400, high=1800)
    return _clip(score)

def _reward_rag_qa(text: str) -> float:
    score = 0.0

    if any(k in text for k in ["根据上述", "根据以上", "根据给定", "根据上面的菜谱", "从这些菜谱"]):
        score += 0.6

    if any(k in text for k in ["菜谱", "做法", "步骤", "这道菜"]):
        score += 0.4

    if any(k in text for k in ["无法确定", "看不出来", "没有给出", "资料中没有说明"]):
        score += 0.3

    score += _len_reward(text, low=200, high=1200)
    return _clip(score)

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
        comp = completions[i]
        prompt = prompts[i]

        text = _completion_text(comp)
        scenario = _scenario_from_prompt(prompt)

        pantry: List[str] = []
        taboos: List[str] = []
        if scenario in ("plan_days", "today_menu"):
            pantry, taboos = _parse_pantry_and_taboos_from_prompt(prompt)

        if scenario in ("plan_days", "today_menu"):
            r = _reward_plan_or_today(text, pantry, taboos)
        elif scenario == "make_healthier":
            r = _reward_make_healthier(text)
        elif scenario == "rag_qa":
            r = _reward_rag_qa(text)
        else:
            r = _len_reward(text, low=200, high=1500)

        rewards.append(float(r))

    for j in range(n, len(completions)):
        text = _completion_text(completions[j])
        rewards.append(float(_len_reward(text, low=200, high=1500)))

    return rewards


# ===================== 训练脚本（带 LoRA） =====================

def parse_args():
    parser = argparse.ArgumentParser()

    # 把这个理解成“base 模型”的路径
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default=r"E:\Agentic recipe\Qwen3-0.6B",
        help="GRPO 的 base 模型（例如本地 Qwen3-0.6B-Instruct 目录）",
    )

    parser.add_argument(
        "--train_file",
        type=str,
        default=r"E:\Agentic recipe\grpo_prompts_multi_2000.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"E:\Agentic recipe\outputs\qwen3_recipes_grpo_multi_lora",
    )

    # ====== 训练超参（按 H800 单卡设置，之后你可以再调） ======
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--num_generations", type=int, default=2)
    parser.add_argument("--max_prompt_length", type=int, default=512)
    parser.add_argument("--max_completion_length", type=int, default=512)

    # ====== LoRA 超参（在 GRPO 阶段新建 LoRA） ======
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    return parser.parse_args()


def main():
    args = parse_args()

    # ========== 1. 加载数据 ==========
    dataset = load_dataset(
        "json",
        data_files=args.train_file,
        split="train",
    ).shuffle(seed=42)

    eval_size = min(100, len(dataset) // 10)
    eval_dataset = dataset.select(range(eval_size))
    train_dataset = dataset.select(range(eval_size, len(dataset)))

    print(f"📊 GRPO 训练集样本数: {len(train_dataset)}, 验证集样本数: {len(eval_dataset)}")

    # ========== 2. Tokenizer / Base 模型 ==========
    print("🚀 加载 tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # GRPO 需要左 padding

    print("🚀 加载 base 模型 ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        device_map="auto",         # 单卡 80G H800 直接 auto 即可
        torch_dtype="bfloat16",    # H800 建议 bf16
        trust_remote_code=True,
    )
    base_model.config.use_cache = False

    # ========== 3. 构建 LoRA（直接在 GRPO 阶段学习） ==========
    print("🔧 构建 LoRA 适配器（GRPO 直接训练 LoRA）...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(base_model, lora_config)
    try:
        model.print_trainable_parameters()
    except AttributeError:
        pass

    # ========== 4. GRPOConfig ==========
    print("⚙️ 配置 GRPOConfig ...")
    training_args = GRPOConfig(
        output_dir=args.output_dir,
        bf16=True,
        remove_unused_columns=False,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        logging_steps=10,
        save_steps=200,
        save_total_limit=3,
        report_to=["none"],

        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,

        # 预热 + Cosine 学习率
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
    )

    # ========== 5. 构建 GRPOTrainer ==========
    print("🏋️ 构建 GRPOTrainer ...")
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        reward_funcs=[recipe_reward],
    )

    # ========== 6. 开始训练 ==========
    print("🔥 开始 GRPO 训练 ...")
    trainer.train()

    # ========== 7. 保存最终模型（含 LoRA 权重） ==========
    print("💾 保存策略模型到：", args.output_dir)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
