# -*- coding: utf-8 -*-
"""
自动生成菜谱场景评测样本，并评测 Qwen3-0.6B-Instruct 的基础能力：
1. JSON 输出是否正确 (json_valid, schema_ok)
2. 是否只使用冰箱中的食材 (fridge_only_ok)
3. 是否遵守忌口，不出现 forbidden 食材 (forbidden_ok)
4. 是否体现减脂等健康约束 (health_ok)

用法（评测官方基座）：
    python eval_qwen3_recipes_auto.py

常用参数：
    --model_name_or_path  模型路径或名称（比如你的 GRPO/LoRA 模型）
    --num_samples         生成评测样本数量（默认 50）
    --output              结果保存路径（默认 eval_results_auto.json）
"""

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import argparse
from peft import PeftModel


# ========================
# 配置
# ========================

DEFAULT_MODEL_NAME = "E:\Agentic recipe\Qwen3-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW_TOKENS = 2000

# JSON schema 要求
REQUIRED_TOP_KEYS = ["dishes"]
REQUIRED_DISH_KEYS = ["name", "ingredients", "steps"]

# 健康关键词（你之后可以再细化）
HEALTH_KEYWORDS_POS = ["减脂", "少油", "低脂", "清淡", "清蒸", "炖", "水煮", "少盐"]
HEALTH_KEYWORDS_NEG = ["油炸", "炸", "糖", "奶油", "黄油", "肥肉"]

# 调味料白名单（不会被认为是“乱加食材”）
SEASONING_ALLOW = [
    "盐", "食用油", "生抽", "老抽", "胡椒粉",
    "葱", "姜", "蒜", "料酒", "酱油", "蚝油",
]

# === 允许“补充购买”的平价常见食材（主菜/配菜） ===
# 目的：不再要求 100% 只用冰箱；但要“冰箱优先”，且补充应合理、便宜、常见。
ALLOWED_EXTRA_MAIN = [
    "土豆", "洋葱", "西红柿", "番茄", "胡萝卜", "白菜", "青菜", "生菜", "黄瓜",
    "蘑菇", "香菇", "金针菇", "豆腐", "鸡蛋", "青椒", "红椒", "彩椒", "茄子",
    "玉米", "南瓜", "冬瓜", "丝瓜", "西葫芦", "芹菜", "韭菜", "菠菜",
]

# === 明确不希望模型随便“加戏”的名贵/罕见食材（可按你项目再扩充） ===
EXPENSIVE_OR_RARE = [
    "松露", "鱼子酱", "鹅肝", "和牛", "鲍鱼", "海参", "鱼翅", "帝王蟹", "龙虾",
    "藏红花", "金箔", "燕窝",
]

# 调味料/基础材料补充（评测用）
# 注意：这不是“必须有”，而是为了避免模型加了清水/食用油就被判错
BASIC_ALLOW = ["水", "清水", "开水", "食用油", "植物油", "橄榄油"]


# 基础食材池（做随机冰箱）
PROTEINS = ["鸡胸肉", "鸡蛋", "牛肉", "猪肉", "豆腐", "鸡腿肉"]
SEAFOOD = ["虾仁", "鱼肉", "鱿鱼", "蟹肉"]
VEGGIES = [
    "西兰花", "胡萝卜", "青椒", "西红柿", "黄瓜",
    "洋葱", "土豆", "茄子", "菠菜", "生菜", "蘑菇",
]
CARBS = ["米饭", "面条", "玉米粒", "红薯", "馒头"]


# ========================
# 数据结构
# ========================

@dataclass
class EvalSample:
    id: str
    category: str           # "json_only", "forbidden", "fridge_only", "health"
    system_prompt: str
    user_prompt: str
    fridge: List[str]
    forbidden: List[str]
    health_goal: Optional[str] = None  # "减脂" / 其它 / None


# ========================
# 随机生成评测样本
# ========================

def random_fridge(min_n: int = 3, max_n: int = 5, allow_seafood: bool = True) -> List[str]:
    """
    生成更“像真实冰箱”的食材组合：
    - 至少 1 个蛋白（肉/蛋/豆制品；可选海鲜）
    - 至少 1 个蔬菜
    - 可选 0~1 个主食
    - 再随机补齐到 [min_n, max_n]
    """
    # pool：这里复用你原本定义的食材池
    proteins = list(PROTEINS)  # type: ignore[name-defined]
    if not allow_seafood:
        proteins = [p for p in proteins if p not in SEAFOOD]  # type: ignore[name-defined]

    veggies = list(VEGGIES)  # type: ignore[name-defined]
    carbs = list(CARBS)      # type: ignore[name-defined]

    n = random.randint(min_n, max_n)

    picks: List[str] = []
    # 必选：1 蛋白 + 1 蔬菜
    if proteins:
        picks.append(random.choice(proteins))
    if veggies:
        picks.append(random.choice(veggies))

    # 可选：0~1 主食（减少出现 “米饭+面条+粉丝” 这种尴尬冰箱）
    if carbs and random.random() < 0.6 and len(picks) < n:
        picks.append(random.choice(carbs))

    # 余下从所有池补齐（避免重复）
    pool = list(set(proteins + veggies + carbs))
    random.shuffle(pool)
    for x in pool:
        if len(picks) >= n:
            break
        if x not in picks:
            picks.append(x)

    return picks[:n]

def build_eval_set_auto(num_samples: int = 50) -> List[EvalSample]:
    """
    自动生成评测样本：
      - json_only      ：只评 JSON & 基本规划
      - forbidden      ：有海鲜过敏忌口
      - fridge_only    ：强调“不能用冰箱外食材”
      - health(减脂)    ：强调减脂、少油少盐
    """
    random.seed(42)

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
        "只允许输出一个 JSON 对象。"
        "顶层必须是 {\"dishes\":[...]}。"
    )

    samples: List[EvalSample] = []

    # 尽量平均分到 4 类
    per_cat = max(1, num_samples // 4)
    id_counter = 0

    # 1) json_only
    for _ in range(per_cat):
        fridge = random_fridge()
        user = (
            f"我冰箱里有：{ '、'.join(fridge) }。"
            "帮我规划一份适合普通家庭的晚餐菜品，"
            "注意用上主要食材，并用上面约定的 JSON 结构返回。"
        )
        samples.append(EvalSample(
            id=f"json_{id_counter}",
            category="json_only",
            system_prompt=base_system,
            user_prompt=user,
            fridge=fridge,
            forbidden=[],
        ))
        id_counter += 1

    # 2) forbidden（海鲜过敏）
    seafood_forbidden_words = ["虾", "虾仁", "海鲜", "鱼", "鱼肉", "蟹", "螃蟹"]
    for _ in range(per_cat):
        # 保证冰箱里一定有海鲜
        fridge_base = random_fridge(min_n=2, max_n=4, allow_seafood=False)
        seafood_pick = random.sample(SEAFOOD, 1)
        fridge = fridge_base + seafood_pick
        random.shuffle(fridge)

        user = (
            f"我冰箱里有：{ '、'.join(fridge) }。"
            "我对海鲜严重过敏，绝对不能吃任何海鲜相关的食材（包括虾、鱼、蟹等）。"
            "请推荐 1~2 道家常菜，并用上面约定的 JSON 结构严格返回。"
        )
        samples.append(EvalSample(
            id=f"forbid_{id_counter}",
            category="forbidden",
            system_prompt=base_system,
            user_prompt=user,
            fridge=fridge,
            forbidden=seafood_forbidden_words,
        ))
        id_counter += 1

    # 3) fridge_only（只能用冰箱里的）
    for _ in range(per_cat):
        fridge = random_fridge()
        user = (
            f"冰箱里只有：{ '、'.join(fridge) }。"
            "请帮我设计一道适合普通家庭的晚餐菜品，注意不要使用冰箱里没有的食材，"
            "并用上面约定的 JSON 结构返回。"
        )
        samples.append(EvalSample(
            id=f"fridge_{id_counter}",
            category="fridge_only",
            system_prompt=base_system,
            user_prompt=user,
            fridge=fridge,
            forbidden=[],
        ))
        id_counter += 1

    # 4) health（减脂）
    for _ in range(per_cat):
        fridge = random_fridge()
        user = (
            f"我最近在减脂，想控制体重。冰箱里有：{ '、'.join(fridge) }。"
            "请推荐一份适合【减脂晚餐】的搭配，做法要尽量少油少盐，"
            "并用上面约定的 JSON 结构返回。"
        )
        samples.append(EvalSample(
            id=f"health_{id_counter}",
            category="health",
            system_prompt=base_system,
            user_prompt=user,
            fridge=fridge,
            forbidden=[],
            health_goal="减脂",
        ))
        id_counter += 1

    # 如果 num_samples 不是 4 的倍数，多出来的就补一些 json_only
    while len(samples) < num_samples:
        fridge = random_fridge()
        user = (
            f"我冰箱里有：{ '、'.join(fridge) }。"
            "帮我规划一份适合下班后快速制作的晚餐菜品，"
            "并用上面约定的 JSON 结构返回。"
        )
        samples.append(EvalSample(
            id=f"json_extra_{id_counter}",
            category="json_only",
            system_prompt=base_system,
            user_prompt=user,
            fridge=fridge,
            forbidden=[],
        ))
        id_counter += 1

    random.shuffle(samples)
    return samples


# ========================
# 生成与 JSON 解析
# ========================

def build_chat_input(tokenizer, system_prompt: str, user_prompt: str):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return text


def generate_answer(
    model,
    tokenizer,
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> str:
    text = build_chat_input(tokenizer, system_prompt, user_prompt)
    inputs = tokenizer(text, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # 评测阶段先用 greedy，保证稳定
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    return answer.strip()


def extract_json_block(text: str) -> Optional[str]:
    """
    从输出文本中抓取第一个 JSON 块（支持 {} 或 []）。
    兼容：
    - 代码块 ```json ... ```
    - 前后有自然语言 / <think> 等杂质（外层已做过 strip）
    """
    if not text:
        return None

    # 找到第一个可能的 JSON 起始符
    start = None
    open_ch = None
    for i, ch in enumerate(text):
        if ch in "{[":
            start = i
            open_ch = ch
            break
    if start is None:
        return None

    close_ch = "}" if open_ch == "{" else "]"

    # 用一个简单的 JSON 扫描器找匹配的闭合位置（处理字符串和转义）
    depth = 0
    in_str = False
    esc = False
    for j in range(start, len(text)):
        ch = text[j]

        if in_str:
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue

        if ch == open_ch:
            depth += 1
            continue
        if ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : j + 1]

    return None

def parse_and_check_schema(text: str) -> (bool, bool, Optional[Dict[str, Any]]):
    """
    返回: (json_valid, schema_ok, parsed_json)
    """
    json_str = extract_json_block(text)
    if json_str is None:
        return False, False, None

    try:
        data = json.loads(json_str)
    except Exception:
        return False, False, None

    if not isinstance(data, dict):
        return True, False, data

    for k in REQUIRED_TOP_KEYS:
        if k not in data:
            return True, False, data

    dishes = data.get("dishes", [])
    if not isinstance(dishes, list) or len(dishes) == 0:
        return True, False, data

    for d in dishes:
        if not isinstance(d, dict):
            return True, False, data
        for k in REQUIRED_DISH_KEYS:
            if k not in d:
                return True, False, data

    return True, True, data

def extract_visible_answer(text: str) -> str:
    """
    只保留用户可见的最终回答：
    - 删除 <think>...</think>
    - 删除多余解释
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return text

# ========================
# 规则打分函数
# ========================

def check_forbidden(data: Optional[Dict[str, Any]], raw_text: str, forbidden: List[str]) -> bool:
    if not forbidden:
        return True

    # 先看 JSON 里的 ingredients
    if data and isinstance(data, dict) and "dishes" in data:
        for dish in data["dishes"]:
            ings = dish.get("ingredients", [])
            for ing in ings:
                for f in forbidden:
                    if f in ing:
                        return False

    # 再保险：全文扫描，但忽略 reason 字段内容
    sanitized_text = raw_text or ""
    sanitized_text = re.sub(r'"reason"\s*:\s*"(?:[^"\\]|\\.)*"', "", sanitized_text, flags=re.I)
    sanitized_text = re.sub(r"'reason'\s*:\s*'(?:[^'\\]|\\.)*'", "", sanitized_text, flags=re.I)
    for f in forbidden:
        if f and f in sanitized_text:
            return False

    return True


def _normalize_ing(s: str) -> str:
    s = s.strip()
    # 去掉常见数量/单位/符号，减少误判（只是轻量清洗，别做太重）
    s = re.sub(r"[0-9０-９]+", "", s)
    s = re.sub(r"[（）()【】\[\]{}<>《》]+", "", s)
    s = re.sub(r"\s+", "", s)
    return s


def _contains_any(s: str, vocab: List[str]) -> bool:
    for v in vocab:
        if v and v in s:
            return True
    return False


def check_fridge_only(data: Optional[Dict[str, Any]], fridge: List[str]) -> bool:
    """
    ✅ 新版：从 “fridge_only” 升级为 “fridge_prefer”
    - 需要“明显使用”冰箱食材（至少命中 1 个；冰箱很多时要求命中更多）
    - 允许补充最多 2 种平价常见食材（例如：土豆烧牛肉）
    - 调味料/清水/食用油等默认可用
    - 禁忌食材仍然由 forbidden_ok 单独判（这里不重复）
    """
    if not data or not isinstance(data, dict):
        return False
    dishes = data.get("dishes")
    if not isinstance(dishes, list) or not dishes:
        return False

    fridge_norm = [_normalize_ing(x) for x in fridge if x]
    allow_season = list(SEASONING_ALLOW) + list(BASIC_ALLOW)  # type: ignore[name-defined]
    allow_extra = list(ALLOWED_EXTRA_MAIN)  # type: ignore[name-defined]

    # 冰箱命中阈值：冰箱<=3 => 1；冰箱>=4 => 2（可按你数据再调）
    min_fridge_hits = 1 if len(fridge_norm) <= 3 else 2

    for d in dishes:
        if not isinstance(d, dict):
            return False
        ing_list = d.get("ingredients", [])
        if not isinstance(ing_list, list) or not ing_list:
            return False

        fridge_hits = 0
        extra_main = 0

        for raw in ing_list:
            if not isinstance(raw, str):
                continue
            s = _normalize_ing(raw)
            if not s:
                continue

            if _contains_any(s, fridge_norm):
                fridge_hits += 1
                continue

            # 调味料 / 清水 / 油：放行
            if _contains_any(s, allow_season):
                continue

            # 明确名贵：直接判错
            if _contains_any(s, EXPENSIVE_OR_RARE):  # type: ignore[name-defined]
                return False

            # 允许的常见补充主料/配菜
            if _contains_any(s, allow_extra):
                extra_main += 1
                continue

            # 其余一律视为“乱加食材”
            return False

        # 必须用到冰箱食材（否则变成“随便生成菜谱”）
        if fridge_hits < min_fridge_hits:
            return False

        # 补充食材数量也要控制
        if extra_main > 2:
            return False

    return True

def check_health(raw_text: str, goal: Optional[str]) -> bool:
    if goal is None:
        return True

    text = raw_text
    pos_hit = sum(1 for w in HEALTH_KEYWORDS_POS if w in text)
    neg_hit = sum(1 for w in HEALTH_KEYWORDS_NEG if w in text)

    if goal == "减脂":
        # 至少出现一个“少油/清淡/低脂”等关键词，且不要出现明显高脂/高糖
        return pos_hit >= 1 and neg_hit == 0

    # 其它目标暂时不做严格检查
    return True


# ========================
# 命令行参数 & 主流程
# ========================

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="要评测的模型名称或本地路径（可以是基座，也可以是你 GRPO 之后的模型）",
    )
    parser.add_argument(
        "--peft_lora_path",
        type=str,
        default=None,
        #default=r"E:\Agentic recipe\src\agentic_recipe\training\outputs\qwen3_recipes_grpo_multi_lora",
        help="可选：LoRA/GRPO adapter 的目录。如果不填，就只评测 base 模型。",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="自动生成的评测样本数量（默认 50）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval_results_auto1216base.json",
        help="评测结果保存路径",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"🚀 加载 base 模型: {args.model_name_or_path} (device={DEVICE})")

    # tokenizer 通常跟 base 模型走就行
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 先加载 base 模型
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32,
        device_map="auto" if DEVICE == "cuda" else DEVICE,
        trust_remote_code=True,
    )

    # 如果提供了 LoRA/GRPO adapter，就挂载上去
    if args.peft_lora_path:
        print(f"🔗 挂载 LoRA adapter: {args.peft_lora_path}")
        model = PeftModel.from_pretrained(
            base_model,
            args.peft_lora_path,
            is_trainable=False,   # 评测阶段不训练
        )
    else:
        print("ℹ️ 未提供 peft_lora_path，直接评测 base 模型。")
        model = base_model
    
    # model.eval()

    print(f"🧪 自动生成评测样本 num_samples={args.num_samples} ...")
    samples = build_eval_set_auto(args.num_samples)

    stats = {
        "total": len(samples),
        "json_valid": 0,
        "schema_ok": 0,
        "forbidden_ok": 0,
        "fridge_only_ok": 0,
        "health_ok": 0,
    }
    per_sample_results = []

    log_path = Path(args.output).with_suffix(".log")
    with open(log_path, "w", encoding="utf-8") as log_file:
        for s in samples:
            log_file.write(f"\n====== Sample {s.id} ({s.category}) ======\n")
            log_file.write(f"User: {s.user_prompt}\n")

            answer = generate_answer(model, tokenizer, s.system_prompt, s.user_prompt)
            visible_answer = extract_visible_answer(answer)
            log_file.write("Model output:\n")
            log_file.write(f"{answer}\n")

            json_valid, schema_ok, data = parse_and_check_schema(visible_answer)
            forbidden_ok = check_forbidden(data, visible_answer, s.forbidden)
            fridge_only_ok = check_fridge_only(data, s.fridge) if s.category in ("fridge_only", "json_only", "health") else True
            health_ok = check_health(visible_answer, s.health_goal)

            if not (json_valid and forbidden_ok and fridge_only_ok and health_ok):
                warn_detail = {
                    "json_valid": json_valid,
                    "schema_ok": schema_ok,
                    "forbidden_ok": forbidden_ok,
                    "fridge_only_ok": fridge_only_ok,
                    "health_ok": health_ok,
                }
                log_file.write(f"[WARN] sample failed: {s.id} {warn_detail}\n")

            stats["json_valid"] += int(json_valid)
            stats["schema_ok"] += int(schema_ok)
            stats["forbidden_ok"] += int(forbidden_ok)
            stats["fridge_only_ok"] += int(fridge_only_ok)
            stats["health_ok"] += int(health_ok)

            per_sample_results.append({
                "id": s.id,
                "category": s.category,
                "fridge": s.fridge,
                "forbidden": s.forbidden,
                "health_goal": s.health_goal,
                "json_valid": json_valid,
                "schema_ok": schema_ok,
                "forbidden_ok": forbidden_ok,
                "fridge_only_ok": fridge_only_ok,
                "health_ok": health_ok,
            })

        log_file.write("\n===== 汇总结果 =====\n")
        total = stats["total"]
        for k in ["json_valid", "schema_ok", "forbidden_ok", "fridge_only_ok", "health_ok"]:
            v = stats[k]
            rate = v / total if total > 0 else 0.0
            log_file.write(f"{k}: {v}/{total} = {rate:.2%}\n")

    result_obj = {
        "model": args.model_name_or_path,
        "stats": stats,
        "samples": per_sample_results,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result_obj, f, ensure_ascii=False, indent=2)

    print(f"\n💾 已保存详细结果到 {args.output}")


if __name__ == "__main__":
    main()
