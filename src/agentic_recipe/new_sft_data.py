"""
构造菜谱 Agent 的多任务 SFT 数据集（约 500 道菜，2~3 条样本/菜）

1. 从下厨房菜谱 jsonl 中按 dish 分组，随机选 500 个不同菜名；
2. 为每道菜生成 2~3 条不同类型的任务：
   - plan_single: 单日晚餐规划（冰箱食材 + 家庭结构 + 健康目标）
   - plan_multi_day: 多天菜单规划（3天）
   - refine_health: 把这道菜改成更健康版本
   - explain_nutrition: 对这道菜做营养 & 适用人群解释
3. 每条样本格式：
   {
     "messages": [
       {"role": "user", "content": "..."},
       {"role": "assistant", "content": "...由 DeepSeek 生成..."}
     ],
     "meta": {...}
   }

注意：
- 使用 FAMILY_PROFILES 限制「家庭结构 + 目标 + 口味」的组合，
  避免出现现实中罕见/非常别扭的组合（比如 老人+增肌+爱吃辣）。
"""

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List

import requests


# ========== 文件路径配置 ==========

# 下厨房基础菜谱 jsonl（每行一个菜谱 dict，包含 dish/name/recipeIngredient/recipeInstructions 等）
BASE_RECIPES_PATH = Path("E:\Agentic recipe\clean_recipes.jsonl")

# 输出的 SFT 数据集
OUTPUT_SFT_PATH = Path("E:\Agentic recipe\sft_recipes_planning_multi_500.jsonl")

# 期望菜品数量
NUM_DISHES = 500

# 每个 dish 最多用多少个原始菜谱作为参考（用于构造 prompt）
MAX_RECIPES_PER_DISH = 2

# 每个 dish 生成多少条 SFT 样本（2~3 条）
MIN_TASKS_PER_DISH = 2
MAX_TASKS_PER_DISH = 3


# ========== DeepSeek API 配置（按你的实际情况修改） ==========

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"  # 示例，按官方文档为准
DEEPSEEK_MODEL = "deepseek-chat"  # 或你实际使用的模型名


def call_deepseek(messages: List[Dict[str, str]], max_tokens: int = 800) -> str:
    """
    调用 DeepSeek Chat API，返回 assistant 文本。
    这里按照类 OpenAI 风格写，你根据 DeepSeek 的文档修改即可。
    """
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.9,
    }
    resp = requests.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


# ========== 现实一些的家庭画像 & 目标配置 ==========

FAMILY_PROFILES: List[Dict[str, Any]] = [
    {
        "id": "young_couple",
        "description": "两位在一线城市工作的年轻夫妻，平时工作忙，下班时间不稳定。",
        "allowed_goals": ["减脂", "轻度增肌", "清淡少油"],
        "spicy_pref_options": ["可以吃一点辣", "口味偏清淡"],
    },
    {
        "id": "family_with_child",
        "description": "三口之家，父母上班，小孩上小学，需要兼顾营养和口味。",
        "allowed_goals": ["营养均衡", "清淡少盐"],
        "spicy_pref_options": ["整体不要太辣", "小孩那份要少辣"],
    },
    {
        "id": "family_with_elderly",
        "description": "家里有两位上班族和一位中老年人，需要控制血糖和血脂。",
        "allowed_goals": ["控糖", "清淡少油", "低盐低脂", "养胃"],
        "spicy_pref_options": ["整体偏清淡", "基本不吃辣"],
    },
    {
        "id": "office_worker_single",
        "description": "单身上班族，经常加班，做饭时间有限，希望吃得健康又省事。",
        "allowed_goals": ["减脂", "高蛋白", "省时省事"],
        "spicy_pref_options": ["可以稍微吃点辣", "清淡一些也可以"],
    },
]


TASK_TYPES = ["plan_single", "plan_multi_day", "refine_health", "explain_nutrition"]


# ========== 工具函数 ==========

def extract_brief_recipe(rec: Dict[str, Any]) -> str:
    """从原始菜谱中抽取一个简短描述（菜名 + 用料概览 + 简要步骤）。"""
    name = rec.get("dish") or rec.get("name") or "这道菜"
    ings = rec.get("recipeIngredient", [])[:8]
    steps = rec.get("recipeInstructions", [])[:5]

    ing_str = "；".join(str(x) for x in ings)
    step_str = "；".join(str(x) for x in steps)

    return f"菜名：{name}\n用料：{ing_str}\n步骤：{step_str}"


def load_and_sample_recipes() -> List[Dict[str, Any]]:
    """
    从 BASE_RECIPES_PATH 按 dish 分组，随机选 NUM_DISHES 个菜，
    每个菜用 1~MAX_RECIPES_PER_DISH 条原始菜谱作为参考。
    """
    assert BASE_RECIPES_PATH.exists(), f"{BASE_RECIPES_PATH} 不存在"

    by_dish: Dict[str, List[Dict[str, Any]]] = {}

    with BASE_RECIPES_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            dish = rec.get("dish") or rec.get("name")
            if not dish or dish == "Unknown":
                continue

            # 简单过滤：必须有步骤
            if not rec.get("recipeInstructions"):
                continue

            by_dish.setdefault(dish, []).append(rec)

    all_dishes = list(by_dish.keys())
    random.shuffle(all_dishes)

    selected_dishes = all_dishes[:NUM_DISHES]
    print(f"🍲 一共发现不同 dish：{len(by_dish)} 种，随机选取 {len(selected_dishes)} 道菜参与 SFT 构造")

    sampled: List[Dict[str, Any]] = []
    for dish in selected_dishes:
        recs = by_dish[dish]
        random.shuffle(recs)
        for rec in recs[:MAX_RECIPES_PER_DISH]:
            sampled.append(rec)

    print(f"✅ 共有 {len(sampled)} 条原始菜谱记录用于构造 prompt")
    return sampled


def choose_family_profile() -> Dict[str, Any]:
    """随机选一个家庭画像。"""
    return random.choice(FAMILY_PROFILES)


def build_plan_single_prompt(brief_recipe: str, dish: str, family: Dict[str, Any]) -> Dict[str, Any]:
    goal = random.choice(family["allowed_goals"])
    spicy_pref = random.choice(family["spicy_pref_options"])

    days = "今晚"
    meal_type = "晚餐"

    user = (
        f"【任务：{days}{meal_type}菜单规划】\n"
        f"家庭情况：{family['description']}\n"
        f"健康/饮食目标：{goal}。\n"
        f"口味偏好：{spicy_pref}。\n"
        f"冰箱里主要有这道菜所需的常见食材，以及一些基础蔬菜鸡蛋等。\n\n"
        f"下面是一道可以作为参考的家常菜菜谱：\n{brief_recipe}\n\n"
        f"请你为这个家庭设计一份{days}的{meal_type}菜单，包含 2~3 道菜，"
        f"可以参考或改造「{dish}」，也可以搭配其他家常菜。"
        f"对于每道菜，请说明：\n"
        f"1. 菜名；\n"
        f"2. 大致用到哪些食材；\n"
        f"3. 简要做法；\n"
        f"4. 为什么适合当前的健康目标和家庭情况。"
    )

    meta = {
        "task_type": "plan_single",
        "family_profile": family["id"],
        "goal": goal,
    }
    return {"user": user, "meta": meta}


def build_plan_multi_day_prompt(brief_recipe: str, dish: str, family: Dict[str, Any]) -> Dict[str, Any]:
    goal = random.choice(family["allowed_goals"])
    spicy_pref = random.choice(family["spicy_pref_options"])

    day_count = random.choice([3, 4, 5])

    user = (
        f"【任务：多天晚餐菜单规划】\n"
        f"家庭情况：{family['description']}\n"
        f"计划时长：未来 {day_count} 天的晚餐。\n"
        f"健康/饮食目标：{goal}。\n"
        f"口味偏好：{spicy_pref}。\n\n"
        f"下面是一道可以参考的家常菜菜谱（仅作为风味和食材参考，不一定每天都做）：\n"
        f"{brief_recipe}\n\n"
        f"请你为这个家庭设计连续 {day_count} 天的晚餐菜单，要求：\n"
        f"- 每天 2~3 道菜；\n"
        f"- 尽量不要每天都做同样的菜，可以适当复用类似做法；\n"
        f"- 整体符合上述健康目标；\n"
        f"- 尽量利用常见的家常食材，不要设计太复杂难实现的菜。\n\n"
        f"请按“第1天、第2天...”的结构依次列出每天的菜单和简要说明。"
    )

    meta = {
        "task_type": "plan_multi_day",
        "family_profile": family["id"],
        "goal": goal,
        "days": day_count,
    }
    return {"user": user, "meta": meta}


def build_refine_health_prompt(brief_recipe: str, dish: str, family: Dict[str, Any]) -> Dict[str, Any]:
    """
    把这道菜做成更健康版本。
    对于有老人的家庭，优先用控糖/清淡/低脂这类目标；
    对年轻人可以用减脂/轻度增肌这类。
    """
    goal = random.choice(family["allowed_goals"])

    user = (
        f"【任务：把这道菜改成更健康的版本】\n"
        f"家庭情况：{family['description']}\n"
        f"健康/饮食目标：{goal}。\n\n"
        f"下面是一道家常菜的原始菜谱（可能比较家常、偏油或偏重口）：\n"
        f"{brief_recipe}\n\n"
        f"请你完成以下工作：\n"
        f"1. 分析这道菜在做法和用料上有哪些地方可能不够健康（比如用油多、盐多、含糖多等）；\n"
        f"2. 在尽量保留原有菜品风味的前提下，给出一个【更健康版本】的用料调整建议（列出主要食材和大致用量原则即可）；\n"
        f"3. 给出一个适合家庭厨房的简要做法步骤；\n"
        f"4. 用几句话总结改良后的好处，特别是为什么更适合“{goal}”这个目标。"
    )

    meta = {
        "task_type": "refine_health",
        "family_profile": family["id"],
        "goal": goal,
    }
    return {"user": user, "meta": meta}


def build_explain_nutrition_prompt(brief_recipe: str, dish: str, family: Dict[str, Any]) -> Dict[str, Any]:
    goal = random.choice(family["allowed_goals"])

    user = (
        f"【任务：解释这道菜的营养特点和适用人群】\n"
        f"家庭情况：{family['description']}，当前的关注点是：{goal}。\n\n"
        f"下面是一道家常菜菜谱：\n"
        f"{brief_recipe}\n\n"
        f"请你用通俗易懂的方式说明：\n"
        f"1. 这道菜大致属于哪种风格（例如：偏油、偏咸、偏甜、清淡、高蛋白、高纤维等）；\n"
        f"2. 大致适合哪些人群，多举几个例子（如：想减脂的人、需要补充蛋白质的人、上班族、孩子、老人等）；\n"
        f"3. 哪些人群需要适当少吃或注意什么问题；\n"
        f"4. 如果一家人都想吃得更健康一点，可以对这道菜做哪几条简单的调整（比如少放油/盐、增加蔬菜、改用别的烹饪方式等）。"
    )

    meta = {
        "task_type": "explain_nutrition",
        "family_profile": family["id"],
        "goal": goal,
    }
    return {"user": user, "meta": meta}


def build_tasks_for_recipe(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    针对单条菜谱，随机选择 2~3 个任务类型，构建 user prompt + meta。
    """
    brief = extract_brief_recipe(rec)
    dish = rec.get("dish") or rec.get("name") or "这道菜"
    family = choose_family_profile()

    # 为这个菜随机抽几个任务类型
    k = random.randint(MIN_TASKS_PER_DISH, MAX_TASKS_PER_DISH)
    task_types = random.sample(TASK_TYPES, k=k)

    tasks: List[Dict[str, Any]] = []

    for t in task_types:
        if t == "plan_single":
            tasks.append(build_plan_single_prompt(brief, dish, family))
        elif t == "plan_multi_day":
            tasks.append(build_plan_multi_day_prompt(brief, dish, family))
        elif t == "refine_health":
            tasks.append(build_refine_health_prompt(brief, dish, family))
        elif t == "explain_nutrition":
            tasks.append(build_explain_nutrition_prompt(brief, dish, family))

    return tasks


# ========== 主流程 ==========

def main():
    recipes = load_and_sample_recipes()

    OUTPUT_SFT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_f = OUTPUT_SFT_PATH.open("w", encoding="utf-8")

    total = 0

    for rec in recipes:
        tasks = build_tasks_for_recipe(rec)

        for t in tasks:
            user_text = t["user"]
            meta = t["meta"]

            messages = [
                {
                    "role": "system",
                    "content": (
                        "你是一个智能中餐饮食与菜谱规划助手，"
                        "擅长根据家庭成员、健康目标和现有食材，"
                        "设计合理的菜单、改良菜谱，并用通俗语言解释营养和适用人群。"
                    ),
                },
                {"role": "user", "content": user_text},
            ]

            try:
                assistant_text = call_deepseek(messages, max_tokens=2000)
            except Exception as e:
                print(f"❌ DeepSeek 调用失败，跳过一个样本: {e}")
                continue

            sft_example = {
                "messages": [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": assistant_text},
                ],
                "meta": {
                    **meta,
                    "source": "xiachufang",
                    "dish": rec.get("dish") or rec.get("name") or "",
                },
            }

            out_f.write(json.dumps(sft_example, ensure_ascii=False) + "\n")
            total += 1

            if total % 50 == 0:
                print(f"✅ 已生成 SFT 样本 {total} 条")

    out_f.close()
    print(f"🎉 生成完成，共 {total} 条 SFT 样本，已写入 {OUTPUT_SFT_PATH}")


if __name__ == "__main__":
    main()
