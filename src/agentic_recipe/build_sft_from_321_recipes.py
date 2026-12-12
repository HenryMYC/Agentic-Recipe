import json
import random
import re
from pathlib import Path

# ====== 路径配置：按你自己的目录改 ======
RECIPES_DATA_PATH = Path(r"E:\Agentic recipe\recipes_data.json")
OUTPUT_PATH = Path(r"E:\Agentic recipe\sft_recipes_321.jsonl")

random.seed(42)


def load_recipes(recipes_path: Path):
    with recipes_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    # data: { dishName -> {...} }
    print(f"✅ 读取到菜谱条目：{len(data)}")
    return data


# ====== 一些小工具函数 ======

def extract_markdown_list(md_text: str):
    """
    把 markdown 里的 - / * 列表项提出来，去掉前缀符号。
    """
    if not md_text:
        return []
    items = []
    for line in md_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(("-", "*")):
            # 去掉开头的 - * 以及可能的空格
            item = re.sub(r"^[-*]\s*", "", line)
            if item:
                items.append(item)
    return items


def join_ingredients(ingredients_md: str, calculation_md: str):
    """
    把 ingredientsAndTools + calculation 合并成一个“用料”部分。
    """
    ings = extract_markdown_list(ingredients_md)
    calc = extract_markdown_list(calculation_md)

    lines = []
    if ings:
        lines.append("【主要原料 & 工具】")
        for it in ings:
            lines.append(f"- {it}")
    if calc:
        lines.append("\n【参考用量（每份或总量）】")
        for it in calc:
            lines.append(f"- {it}")

    return "\n".join(lines) if lines else ""


def join_steps(steps_md: str):
    """
    把 steps 的 markdown 列表转为 1. 2. 3. 形式。
    """
    steps = extract_markdown_list(steps_md)
    if not steps:
        return ""
    lines = ["【详细步骤】"]
    for i, step in enumerate(steps, start=1):
        lines.append(f"{i}. {step}")
    return "\n".join(lines)


def difficulty_to_text(d: int):
    mapping = {
        1: "★☆☆☆（入门难度，适合新手）",
        2: "★★☆☆（基础难度，稍微动手就行）",
        3: "★★★☆（中等难度，需要一点经验）",
        4: "★★★★（进阶难度，步骤较多）",
    }
    return mapping.get(d, "★☆☆☆（入门难度）")


def taste_to_text(taste_list):
    if not taste_list:
        return ""
    return "、".join(taste_list)


def is_good_for_kid(tags):
    return "kid_friendly" in (tags.get("suitability") or [])


def is_good_for_pregnancy(tags):
    return "pregnancy_safe" in (tags.get("suitability") or [])


def is_spicy(tags, dish_name: str):
    taste = tags.get("taste") or []
    if any(t in taste for t in ["辣", "麻", "微辣"]):
        return True
    # 菜名里带“辣”“麻辣”也算
    return any(x in dish_name for x in ["辣", "麻辣"])


def is_lowfat_like(dish_name: str):
    # 简单规则：名字里出现减脂/低脂/荞麦/清蒸 等
    keywords = ["减脂", "低脂", "轻食", "荞麦", "清蒸", "水煮"]
    return any(k in dish_name for k in keywords)


# ====== 场景 A：菜谱教学 ======

def build_teach_recipe_example(dish_name: str, recipe: dict):
    raw = recipe["rawContent"]
    desc = (raw.get("description") or "").strip()
    ingredients = join_ingredients(raw.get("ingredientsAndTools") or "",
                                   raw.get("calculation") or "")
    steps = join_steps(raw.get("steps") or "")
    diff_text = difficulty_to_text(recipe.get("difficulty", 1))

    if not ingredients or not steps:
        # 步骤或用料缺失时，不生成 A 类样本，避免教不明白
        return None

    user = (
        f"我想学做「{dish_name}」，请给我详细的做法，包含：\n"
        f"1. 菜品简介\n"
        f"2. 用料表（含大致用量）\n"
        f"3. 步骤说明\n"
        f"要求适合普通家庭厨房，步骤清晰，少一点废话。"
    )

    ans_parts = []
    ans_parts.append(f"菜名：{dish_name}")
    if desc:
        # 去掉 markdown 标题前缀
        desc_clean = re.sub(r"^#+\s*", "", desc).strip()
        ans_parts.append(f"\n【菜品简介】\n{desc_clean}")
    ans_parts.append(f"\n【难度评估】\n{diff_text}")
    ans_parts.append(f"\n{ingredients}")
    ans_parts.append(f"\n{steps}")

    assistant = "\n".join(ans_parts)

    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "meta": {
            "dishName": dish_name,
            "scenario": "teach_recipe",
        },
    }


# ====== 场景 B：冰箱食材推荐 ======

def pick_key_ingredients(ingredients_md: str, max_n=4):
    items = extract_markdown_list(ingredients_md)
    # 只取“明显是食材”的：过滤掉括号内解释比较多的、像是说明的行
    cleaned = []
    for it in items:
        # 简单过滤：太长的行一般是说明，不作为冰箱原始食材
        if len(it) > 25:
            continue
        cleaned.append(it)
    random.shuffle(cleaned)
    return cleaned[:max_n]


def build_fridge_example(dish_name: str, recipe: dict):
    raw = recipe["rawContent"]
    ingredients_md = raw.get("ingredientsAndTools") or ""
    key_ings = pick_key_ingredients(ingredients_md, max_n=4)
    if len(key_ings) < 2:
        return None

    ings_text = "、".join(key_ings)

    user = (
        f"我家现在有这些食材：{ings_text}，"
        f"想做点简单快手的家常菜，你可以帮我推荐 1~2 道适合的菜，并简单说明理由吗？"
    )

    # 简单做法：主要推荐当前这道 + 再鼓励多样性（你后面 RAG 再补）
    assistant = (
        f"根据你现在的食材，我优先推荐这道菜：{dish_name}。\n\n"
        f"推荐理由：\n"
        f"- 和你现在的食材高度匹配：{ings_text}\n"
        f"- 做法不算复杂，适合日常家庭厨房\n"
        f"- 口味偏家常，大多数人都能接受\n\n"
        f"如果你愿意尝试其它做法，也可以用这些食材做一些简单的炒菜或汤品，"
        f"比如：把部分食材切小块，做成清炒或简单炖汤，口味也会不错。"
    )

    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "meta": {
            "dishName": dish_name,
            "scenario": "fridge_recommendation",
            "fridge_ingredients": key_ings,
        },
    }


# ====== 场景 C：个性化健康 / 人群改良 ======

def build_personalized_example(dish_name: str, recipe: dict):
    tags = recipe.get("tags") or {}
    raw = recipe["rawContent"]
    ingredients_md = raw.get("ingredientsAndTools") or ""
    steps_md = raw.get("steps") or ""

    # 如果基本信息缺失，就不生成
    if not ingredients_md or not steps_md:
        return None

    # 结合标签设计「现实世界合理」的需求
    scene_type = None
    user_require = None

    # 1) 适合小朋友
    if is_good_for_kid(tags):
        scene_type = "kid_friendly_adjust"
        user_require = "适合 3~8 岁小朋友，清淡少油不过咸"

    # 2) 孕期适用
    elif is_good_for_pregnancy(tags):
        scene_type = "pregnancy_safe_adjust"
        user_require = "适合孕期饮食，注意少辣少生冷，食材卫生安全"

    # 3) 辣 → 降辣 / 微辣
    elif is_spicy(tags, dish_name):
        scene_type = "less_spicy_adjust"
        user_require = "整体保持原本的风味，但把辣度调整为微辣或不辣，更适合大众"

    # 4) 看起来就很减脂向的菜名 → 减脂期稳定输出
    elif is_lowfat_like(dish_name):
        scene_type = "diet_adjust"
        user_require = "适合减脂期，一人份控制热量的同时尽量保留饱腹感"

    if scene_type is None:
        return None

    user = (
        f"下面这道菜是「{dish_name}」，请在现有做法基础上做一个改良版，让它{user_require}：\n\n"
        f"请你说明：\n"
        f"1. 哪些调料或烹饪步骤需要调整（例如油、盐、辣椒等）\n"
        f"2. 给出改良后的【用料建议】\n"
        f"3. 给出改良后的【关键步骤说明】，尽量保持口味接近原版"
    )

    # 回答：我们不照抄原 steps，而是“总结 + 标注改动点”
    ingredients_list = extract_markdown_list(ingredients_md)
    steps_list = extract_markdown_list(steps_md)

    # 做一个比较通用的改良说明
    modify_tips = []
    if "less_spicy" in scene_type:
        modify_tips.append("减少或去掉干辣椒、辣椒油、花椒等辛辣调料，用香菇、葱姜蒜等提升香气。")
    if "diet" in scene_type:
        modify_tips.append("减少用油量，能用煮/蒸/焯的步骤就尽量不用大火煎炸。")
    if "kid_friendly" in scene_type:
        modify_tips.append("控制盐和重口味调料，用少量酱油、蚝油替代大勺的盐。")
    if "pregnancy" in scene_type:
        modify_tips.append("避免半生不熟的食材，确保肉类彻底加热，生冷配菜焯水后再食用。")

    assistant_parts = []
    assistant_parts.append(f"下面是「{dish_name}」的{user_require}版本改良建议：\n")

    if modify_tips:
        assistant_parts.append("【总体改良思路】")
        for i, tip in enumerate(modify_tips, start=1):
            assistant_parts.append(f"{i}. {tip}")

    if ingredients_list:
        assistant_parts.append("\n【建议用料调整示例】")
        assistant_parts.append("在原有食材基础上：")
        for it in ingredients_list[:8]:
            assistant_parts.append(f"- {it}（根据上述原则适当减油减盐/调整分量）")
        assistant_parts.append("具体用量可以按人数和口味适当微调。")

    if steps_list:
        assistant_parts.append("\n【关键步骤改良示例】")
        for i, step in enumerate(steps_list[:6], start=1):
            # 不做复杂 NLP，直接提示“按改良思路做”
            assistant_parts.append(f"{i}. {step}（在这一环节中，按上述原则调整火候和调料用量）")

    assistant = "\n".join(assistant_parts)

    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "meta": {
            "dishName": dish_name,
            "scenario": scene_type,
        },
    }


# ====== 主流程 ======

def main():
    print(111111111111111)
    data = load_recipes(RECIPES_DATA_PATH)

    all_examples = []

    dish_items = list(data.items())
    random.shuffle(dish_items)  # 打乱，避免菜名顺序对训练有偏

    for dish_name, recipe in dish_items:
        raw = recipe.get("rawContent") or {}
        if not raw:
            continue

        # ---- A: 教学样本 ----
        ex_a = build_teach_recipe_example(dish_name, recipe)
        if ex_a:
            all_examples.append(ex_a)

        # ---- B: 冰箱食材样本 ----
        ex_b = build_fridge_example(dish_name, recipe)
        if ex_b:
            all_examples.append(ex_b)

        # ---- C: 个性化改良样本 ----
        ex_c = build_personalized_example(dish_name, recipe)
        if ex_c:
            all_examples.append(ex_c)

    print(f"✅ 最终生成 SFT 样本数：{len(all_examples)}")

    # 可以在这里做一个上限控制，比如最多 1000 条
    MAX_SAMPLES = 1000
    if len(all_examples) > MAX_SAMPLES:
        all_examples = all_examples[:MAX_SAMPLES]
        print(f"⚠️ 截断为前 {MAX_SAMPLES} 条。")

    # 写出 jsonl
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"💾 已保存到：{OUTPUT_PATH}")


if __name__ == "__main__":
    main()
