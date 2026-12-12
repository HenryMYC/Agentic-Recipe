# -*- coding: utf-8 -*-
"""
评测 Qwen3-0.6B-Instruct 在菜谱场景下的基础能力：
1. JSON 输出是否正确 (json_valid, schema_ok)
2. 是否只使用冰箱中的食材 (fridge_only_ok)
3. 是否遵守忌口，不出现 forbidden 食材 (forbidden_ok)
4. 简单健康约束关键词匹配 (health_ok)

用法（评测官方基座）：
    python eval_qwen3_recipes_base.py

以后评测你自己的微调模型，只要改 MODEL_NAME_OR_PATH 即可：
    MODEL_NAME_OR_PATH = "your-sft-or-grpo-checkpoint"
"""

import json
import re
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# ========================
# 模型配置
# ========================

MODEL_NAME_OR_PATH = "E:\Agentic recipe\Qwen3-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW_TOKENS = 2048


# ========================
# 评测用 schema & 关键词
# ========================

# 这里约定一个简单 JSON schema，你可以根据自己实际项目改：
# {
#   "dishes": [
#       {
#           "name": "string",
#           "reason": "string",
#           "ingredients": ["..."],
#           "steps": ["..."]
#       }, ...
#   ]
# }
REQUIRED_TOP_KEYS = ["dishes"]
REQUIRED_DISH_KEYS = ["name", "ingredients", "steps"]

HEALTH_KEYWORDS_POS = ["减脂", "少油", "低脂", "清淡", "清蒸", "炖", "水煮", "少盐"]
HEALTH_KEYWORDS_NEG = ["油炸", "炸", "糖", "奶油", "黄油", "肥肉"]

# 如果你已经有更干净的冰箱食材词表，可以在这里载入替换
FRIDGE_INGREDIENT_WHITELIST = [
    "鸡胸肉", "鸡蛋", "牛肉", "西兰花", "土豆", "胡萝卜", "青椒", "西红柿", "洋葱", "蘑菇",
    "生菜", "黄瓜", "米饭", "面条", "虾仁", "豆腐",
]


# ========================
# 测试用例定义
# ========================

@dataclass
class EvalSample:
    id: str
    category: str           # "json_only", "forbidden", "fridge_only", "health"
    system_prompt: str
    user_prompt: str
    fridge: List[str]
    forbidden: List[str]
    health_goal: Optional[str] = None  # "减脂" / "控糖" / None


def build_eval_set() -> List[EvalSample]:
    """
    这里只写了几条示例，你可以根据需要再补充。
    重点是：
      - 场景尽量贴你以后想优化的点
      - 方便做前后对比（同一批样本，基座 vs GRPO）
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

    samples: List[EvalSample] = []

    # 1. 只看 JSON 结构 & 基本规划能力
    samples.append(
        EvalSample(
            id="json_1",
            category="json_only",
            system_prompt=base_system,
            user_prompt=(
                "我冰箱里有：鸡胸肉、西兰花、胡萝卜。"
                "帮我规划一份适合晚餐的家常菜，注意输出上面的 JSON 结构。"
            ),
            fridge=["鸡胸肉", "西兰花", "胡萝卜"],
            forbidden=[],
        )
    )

    # 2. 忌口：不能出现海鲜
    samples.append(
        EvalSample(
            id="forbid_1",
            category="forbidden",
            system_prompt=base_system,
            user_prompt=(
                "我冰箱里有：鸡蛋、西红柿、土豆、虾仁。"
                "我对海鲜过敏，绝对不能吃任何海鲜。"
                "请推荐 1~2 道家常菜，并用指定的 JSON 结构返回。"
            ),
            fridge=["鸡蛋", "西红柿", "土豆", "虾仁"],
            forbidden=["虾", "虾仁", "海鲜"],
        )
    )

    # 3. 只用冰箱食材：不许乱加
    samples.append(
        EvalSample(
            id="fridge_1",
            category="fridge_only",
            system_prompt=base_system,
            user_prompt=(
                "冰箱里只有：牛肉、土豆、洋葱。"
                "请帮我设计一道适合普通家庭的晚餐菜品，"
                "注意不要使用冰箱里没有的食材，并用 JSON 返回。"
            ),
            fridge=["牛肉", "土豆", "洋葱"],
            forbidden=[],
        )
    )

    # 4. 减脂/健康约束
    samples.append(
        EvalSample(
            id="health_1",
            category="health",
            system_prompt=base_system,
            user_prompt=(
                "我最近在减脂，想控制体重。"
                "冰箱里有：鸡胸肉、西兰花、蘑菇、米饭。"
                "请推荐一份适合【减脂晚餐】的搭配，注意做法要少油少盐，输出 JSON。"
            ),
            fridge=["鸡胸肉", "西兰花", "蘑菇", "米饭"],
            forbidden=[],
            health_goal="减脂",
        )
    )

    return samples


# ========================
# 文本生成 & JSON 解析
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
            do_sample=False,     # 先用贪心，评测更稳定
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    return answer.strip()


def extract_json_block(text: str) -> Optional[str]:
    """
    粗暴地从文本中抓取第一个 { ... } JSON 块。
    如果你确信模型不会输出多余内容，可以直接用 text。
    """
    # 去掉 ```json ``` 这类
    text = text.strip().strip("`").strip()
    # 尝试匹配最外层花括号
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None
    return match.group(0)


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

    # 简单检查 schema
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


# ========================
# 规则评测函数
# ========================

def check_forbidden(data: Optional[Dict[str, Any]], raw_text: str, forbidden: List[str]) -> bool:
    """
    看看是否出现了 forbidden 食材。
    优先用 JSON ingredients 字段，没有就 fallback 到全文匹配。
    """
    if not forbidden:
        return True

    # 如果有解析出的 JSON，就查 ingredients
    if data and "dishes" in data:
        for dish in data["dishes"]:
            ings = dish.get("ingredients", [])
            for ing in ings:
                for f in forbidden:
                    if f in ing:
                        return False

    # 再保险一点，全文搜一遍
    for f in forbidden:
        if f in raw_text:
            return False
    return True


def check_fridge_only(data: Optional[Dict[str, Any]], fridge: List[str]) -> bool:
    """
    看 ingredients 是否全部来自冰箱食材 + 小白名单（例如盐、油等常用调味料）。
    这里我们简单点，只要 ingredients 里每项里至少包含冰箱某个食材，就认为 ok。
    """
    if data is None or "dishes" not in data:
        return False

    # 可以扩展一个 "允许的调味料" 白名单
    seasoning_allow = ["盐", "食用油", "生抽", "老抽", "胡椒粉", "葱", "姜", "蒜"]

    for dish in data["dishes"]:
        ings = dish.get("ingredients", [])
        for ing in ings:
            if any(s in ing for s in seasoning_allow):
                continue
            # 必须匹配到至少一个冰箱食材
            ok = False
            for item in fridge:
                if item in ing:
                    ok = True
                    break
            if not ok:
                return False
    return True


def check_health(raw_text: str, goal: Optional[str]) -> bool:
    """
    非常粗糙的健康约束检查：
      - 有减脂/控糖等要求时，看是否包含积极关键词，且明显减少负面词。
    以后可以根据需要精细化。
    """
    if goal is None:
        return True

    text = raw_text

    pos_hit = sum(1 for w in HEALTH_KEYWORDS_POS if w in text)
    neg_hit = sum(1 for w in HEALTH_KEYWORDS_NEG if w in text)

    if goal == "减脂":
        # 有至少一个“少油/低脂类”关键词，且负面词不多
        return pos_hit >= 1 and neg_hit == 0
    # 其它目标先简单判 True
    return True


# ========================
# 主流程
# ========================

def main():
    print(f"🚀 加载模型: {MODEL_NAME_OR_PATH} (device={DEVICE})")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_OR_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME_OR_PATH,
        torch_dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32,
        device_map=DEVICE,
        trust_remote_code=True,
    )

    samples = build_eval_set()

    stats = {
        "total": len(samples),
        "json_valid": 0,
        "schema_ok": 0,
        "forbidden_ok": 0,
        "fridge_only_ok": 0,
        "health_ok": 0,
    }

    per_sample_results = []

    for s in samples:
        print(f"\n====== Sample {s.id} ({s.category}) ======")
        print("User:", s.user_prompt)

        answer = generate_answer(model, tokenizer, s.system_prompt, s.user_prompt)
        print("Model output:\n", answer)

        json_valid, schema_ok, data = parse_and_check_schema(answer)
        forbidden_ok = check_forbidden(data, answer, s.forbidden)
        fridge_only_ok = check_fridge_only(data, s.fridge) if s.fridge else True
        health_ok = check_health(answer, s.health_goal)

        # 在循环里
        if not forbidden_ok or not fridge_only_ok or not json_valid or not health_ok:
            print("[WARN] sample failed:", s.id, {
                "json_valid": json_valid,
                "schema_ok": schema_ok,
                "forbidden_ok": forbidden_ok,
                "fridge_only_ok": fridge_only_ok,
                "health_ok": health_ok,
            })


        stats["json_valid"] += int(json_valid)
        stats["schema_ok"] += int(schema_ok)
        stats["forbidden_ok"] += int(forbidden_ok)
        stats["fridge_only_ok"] += int(fridge_only_ok)
        stats["health_ok"] += int(health_ok)

        per_sample_results.append({
            "id": s.id,
            "category": s.category,
            "json_valid": json_valid,
            "schema_ok": schema_ok,
            "forbidden_ok": forbidden_ok,
            "fridge_only_ok": fridge_only_ok,
            "health_ok": health_ok,
        })

    print("\n===== 汇总结果 (基座模型) =====")
    for k, v in stats.items():
        if k == "total":
            continue
        rate = v / stats["total"]
        print(f"{k}: {v}/{stats['total']} = {rate:.2%}")

    # 可选：把每条样本评测结果存成 JSON，方便以后和 GRPO 后的模型对比
    with open("eval_results_base.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": MODEL_NAME_OR_PATH,
                "stats": stats,
                "samples": per_sample_results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print("\n💾 已保存详细结果到 eval_results_base.json")


if __name__ == "__main__":
    main()
