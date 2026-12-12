#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
构造菜谱智能体项目的数据：
1. 从 recipe_corpus_full.json/.jsonl 读取原始下厨房数据，做清洗 + 限制每个 dish 的最多菜谱数，
   输出 clean_recipes.jsonl，并打印剩余 dish / recipe 数量。
2. 基于 clean_recipes.jsonl 生成：
   - sft_recipes_25k.jsonl  （用于 Qwen3-0.6B LoRA SFT）
   - grpo_prompts_1500.jsonl（用于 GRPO 的任务 prompt）
"""

import json
import random
from collections import defaultdict
from pathlib import Path


# ====== 通用配置 ======
INPUT_PATH = Path(r".\data\recipe_corpus_full.json")   # TODO: 改成你的真实路径
CLEAN_RECIPES_PATH = Path("clean_recipes.jsonl")

SFT_OUTPUT_PATH = Path("sft_recipes_25k.jsonl")
GRPO_OUTPUT_PATH = Path("grpo_prompts_1500.jsonl")

TARGET_SFT = 25_000          # 目标 SFT 样本数
TARGET_GRPO_PROMPTS = 1_500  # 目标 GRPO 场景数量
MAX_RECIPES_PER_DISH = 5     # 每个 dish 最多保留多少条菜谱（用于清洗）


# ====== 1. 读取原始数据（支持 JSON 和 JSONL 两种格式） ======
def iter_recipes(path: Path):
    """
    迭代输出原始菜谱，每条是一个 dict。
    兼容两种格式：
      - [ { ... }, { ... }, ... ]  纯 JSON 列表
      - 每行一个 JSON 对象的 JSONL
    """
    with path.open("r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)
        if first_char == "[":
            # JSON 数组
            data = json.load(f)
            for obj in data:
                if obj:
                    yield obj
        else:
            # JSONL
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj:
                    yield obj


# ====== 2. 清洗规则 ======
def is_high_quality(recipe: dict) -> bool:
    """判断一条菜谱是否满足基本质量要求"""
    dish = recipe.get("dish")
    if not dish or dish == "Unknown":
        return False

    ingredients = recipe.get("recipeIngredient") or []
    steps = recipe.get("recipeInstructions") or []
    desc = recipe.get("description") or ""

    # 配料 & 步骤数量限制
    if len(ingredients) < 3:
        return False
    if not (4 <= len(steps) <= 30):
        return False

    # 简介长度限制
    if len(desc) < 10:
        return False

    # 过滤极端短/长的文本
    total_text = desc + " ".join(ingredients) + " ".join(steps)
    if len(total_text) < 80 or len(total_text) > 2000:
        return False

    return True


def clean_and_save_recipes():
    """
    读取原始数据，按规则清洗 + 限制每个 dish 的条数，
    将结果写入 clean_recipes.jsonl，并打印统计信息。
    """
    dish_counts = defaultdict(int)
    total_raw = 0
    total_kept = 0

    CLEAN_RECIPES_PATH.unlink(missing_ok=True)

    with CLEAN_RECIPES_PATH.open("w", encoding="utf-8") as out_f:
        for recipe in iter_recipes(INPUT_PATH):
            total_raw += 1
            if not is_high_quality(recipe):
                continue

            dish = recipe.get("dish") or recipe.get("name") or "Unknown"
            if dish_counts[dish] >= MAX_RECIPES_PER_DISH:
                continue

            dish_counts[dish] += 1
            total_kept += 1
            out_f.write(json.dumps(recipe, ensure_ascii=False) + "\n")

    print("=== 清洗结果统计 ===")
    print(f"原始菜谱总数: {total_raw}")
    print(f"保留后菜谱数: {total_kept}")
    print(f"保留后 dish 数: {len(dish_counts)}")
    print(f"每个 dish 至多 {MAX_RECIPES_PER_DISH} 条")
    print(f"清洗后数据已写入: {CLEAN_RECIPES_PATH.resolve()}")


# ====== 3. SFT 样本构造模板 ======
def format_ingredients(ingredients):
    return "\n".join(f"- {ing}" for ing in ingredients)


def format_steps(steps, max_steps=None):
    if max_steps:
        steps = steps[:max_steps]
    return "\n".join(f"{i+1}. {s}" for i, s in enumerate(steps))


def make_sft_example_recipe_detail(r: dict):
    dish = r.get("dish") or r.get("name") or "这道菜"
    user = (
        f"我想学做「{dish}」，请给我详细的做法，"
        f"包括【用料】和【步骤】，适合普通家庭厨房。"
    )

    ingredients = r.get("recipeIngredient") or []
    steps = r.get("recipeInstructions") or []
    desc = r.get("description") or ""

    assistant = (
        f"菜名：{dish}\n"
        f"简介：{desc}\n\n"
        f"用料：\n{format_ingredients(ingredients)}\n\n"
        f"做法步骤：\n{format_steps(steps)}\n"
        f"\n小贴士：根据这道菜的特点，注意控制火候和时间，避免食材过熟或口感变差。"
    )

    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant}
        ]
    }


def make_sft_example_by_ingredients(r: dict):
    import re

    dish = r.get("dish") or r.get("name") or "这道菜"
    ingredients = r.get("recipeIngredient") or []
    steps = r.get("recipeInstructions") or []

    if len(ingredients) < 3 or len(steps) < 4:
        return None

    # 简单抽取食材名（去掉数量）
    def get_name(ing):
        # 以第一个非数字/单位的词为食材名的粗略写法
        return re.split(r"[0-9克毫升个勺匙/（）()\s]+", ing)[-1] or ing

    sample_ings = random.sample(ingredients, k=min(3, len(ingredients)))
    available = "、".join(get_name(ing) for ing in sample_ings)

    user = (
        f"我家现在有这些食材：{available}，"
        f"想做点简单快手的家常菜，最好是类似「{dish}」这种口味，"
        f"你可以推荐1~2道菜并简单说明理由吗？"
    )

    assistant = (
        f"根据你现在的食材，优先推荐这道菜：{dish}。\n\n"
        f"推荐理由：\n"
        f"- 主要食材与现有食材高度重合：{available}；\n"
        f"- 做法不算复杂，适合日常家庭；\n"
        f"- 口味偏家常，比较大众化。\n\n"
        f"做法简要：\n{format_steps(steps, max_steps=6)}"
    )

    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant}
        ]
    }


def make_sft_example_healthier(r: dict):
    dish = r.get("dish") or r.get("name") or "这道菜"
    ingredients = r.get("recipeIngredient") or []
    steps = r.get("recipeInstructions") or []
    desc = r.get("description") or ""

    user = (
        f"下面这道菜是「{dish}」，我想做成【减脂版/少油少盐版】，"
        f"尽量保留原来的口味，同时更健康，帮我调整用料和做法：\n\n"
        f"简介：{desc}\n"
        f"用料：{'; '.join(ingredients)}\n"
        f"步骤：{'；'.join(steps)}\n"
    )

    assistant = (
        f"好的，下面是「{dish}」的减脂版改良建议：\n\n"
        f"用料调整：\n"
        f"- 尽量减少烹饪用油，可以使用不粘锅、空气炸锅等方式代替油炸；\n"
        f"- 控制盐和含糖调料的用量，适量用香料和醋提升风味；\n"
        f"- 适当增加蔬菜比例，提高膳食纤维。\n\n"
        f"做法调整示例：\n"
        f"1. 能用蒸、煮、焯水的步骤尽量不用过油；\n"
        f"2. 翻炒时用中小火少油快炒，避免长时间大火爆炒；\n"
        f"3. 收汁时减少糖和盐，先少量多次试味；\n"
        f"4. 搭配一份凉拌或清炒蔬菜作为配菜，整体更清爽。\n"
    )

    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant}
        ]
    }


def load_clean_recipes():
    recipes = []
    with CLEAN_RECIPES_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            recipes.append(json.loads(line))
    return recipes


def build_sft_dataset():
    """基于 clean_recipes.jsonl 生成 SFT 数据集"""
    recipes = load_clean_recipes()
    print(f"[SFT] 从清洗后的菜谱中读取到 {len(recipes)} 条。")

    random.shuffle(recipes)
    sft_examples = []

    for r in recipes:
        if len(sft_examples) >= TARGET_SFT:
            break

        cands = []
        cands.append(make_sft_example_recipe_detail(r))
        ex2 = make_sft_example_by_ingredients(r)
        if ex2:
            cands.append(ex2)
        cands.append(make_sft_example_healthier(r))

        random.shuffle(cands)
        for ex in cands:
            if len(sft_examples) >= TARGET_SFT:
                break
            sft_examples.append(ex)

    print(f"[SFT] 最终生成样本数: {len(sft_examples)}")
    SFT_OUTPUT_PATH.unlink(missing_ok=True)
    with SFT_OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for ex in sft_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"[SFT] 已写入: {SFT_OUTPUT_PATH.resolve()}")


# ====== 4. GRPO prompt 构造 ======
def load_all_ingredient_names(sample_limit=200_000):
    """从部分菜谱中抽取食材名，组成 '冰箱食材池'。"""
    names = set()
    with CLEAN_RECIPES_PATH.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= sample_limit:
                break
            r = json.loads(line)
            for ing in r.get("recipeIngredient", []):
                # 粗略抽取：以第一个非数字/单位的词为名
                name = ing.strip()
                # 简单去掉数量（很粗糙，但够用）
                for ch in "0123456789克公斤毫升大勺小勺勺匙个片根段条粒撮袋盒罐（ ）()/":
                    name = name.replace(ch, "")
                name = name.strip()
                if name:
                    names.add(name)
    return list(names)


def random_user_profile():
    tastes = [["清淡"], ["微辣"], ["无辣"], ["重口味"], ["家常口味"], []]
    avoids = [["花生"], ["海鲜"], ["牛肉"], ["内脏"], ["香菜"], ["猪肉"], []]
    goals = [["减脂"], ["增肌"], ["控制血糖"], ["低盐低油"], []]

    return {
        "members": random.choice([1, 2, 3, 4]),
        "has_kid": random.choice([True, False]),
        "has_elder": random.choice([True, False]),
        "taste": random.choice(tastes),
        "avoid": random.choice(avoids),
        "goal": random.choice(goals),
    }


def build_grpo_prompts():
    """生成 GRPO 训练用的 prompt 列表"""
    pantry_pool = load_all_ingredient_names()
    print(f"[GRPO] 冰箱食材池大小: {len(pantry_pool)}")

    grpo_prompts = []

    for _ in range(TARGET_GRPO_PROMPTS):
        profile = random_user_profile()
        pantry = random.sample(pantry_pool, k=random.randint(5, 12))

        prompt = f"""
你现在是一个智能家庭饮食规划助手。

【家庭信息】
- 成员数：{profile['members']}
- 是否有小孩：{"有" if profile["has_kid"] else "无"}
- 是否有老人：{"有" if profile["has_elder"] else "无"}
- 口味偏好：{"、".join(profile["taste"]) or "无特别偏好"}
- 忌口：{"、".join(profile["avoid"]) or "无"}
- 健康目标：{"、".join(profile["goal"]) or "普通均衡饮食"}

【冰箱现有食材】
- {"、".join(pantry)}

【任务】
请帮他们规划未来 3 天的晚餐，每天提供 2 道菜（1 荤 1 素菜），要求：
- 尽量优先用掉已有食材，减少浪费；
- 符合口味偏好和健康目标；
- 不使用忌口食材；
- 输出结构化结果：按天列出菜名、主要食材、简单做法，并用 Markdown 列表展示。
""".strip()

        grpo_prompts.append({"prompt": prompt})

    GRPO_OUTPUT_PATH.unlink(missing_ok=True)
    with GRPO_OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for p in grpo_prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"[GRPO] 已生成 GRPO prompt 数量: {len(grpo_prompts)}")
    print(f"[GRPO] 已写入: {GRPO_OUTPUT_PATH.resolve()}")


# ====== main ======
if __name__ == "__main__":
    print("Step 1: 清洗原始菜谱数据...")
    clean_and_save_recipes()
    print("\nStep 2: 构造 SFT 数据集...")
    build_sft_dataset()
    print("\nStep 3: 构造 GRPO prompt 数据集...")
    build_grpo_prompts()
    print("\n全部完成 ✅")
