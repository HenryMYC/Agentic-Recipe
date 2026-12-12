# build_sft_from_321_recipes_v2.py

import json
import random
import re
from pathlib import Path

# ====== 路径：按你自己环境改 ======
RECIPES_DATA_PATH = Path(r"E:\Agentic recipe\recipes_data.json")
OUTPUT_PATH = Path(r"E:\Agentic recipe\sft_recipes_321_with_smalltalk.jsonl")

random.seed(42)

# ====== 图片 markdown 清洗 ======
IMG_PATTERN = re.compile(r'!\[[^\]]*\]\([^)]*\)')

def strip_md_images(text: str) -> str:
    if not text:
        return text
    text = IMG_PATTERN.sub("", text)
    # 压缩多余空行
    text = re.sub(r'\n\s*\n+', "\n\n", text)
    return text.strip()


def load_recipes(recipes_path: Path):
    with recipes_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"✅ 读取到菜谱条目：{len(data)}")
    return data


# ====== 工具函数 ======
def extract_markdown_list(md_text: str):
    if not md_text:
        return []
    items = []
    for line in md_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(("-", "*")):
            item = re.sub(r"^[-*]\s*", "", line)
            if item:
                items.append(item)
    return items


def join_ingredients(ingredients_md: str, calculation_md: str):
    ingredients_md = strip_md_images(ingredients_md)
    calculation_md = strip_md_images(calculation_md)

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
    steps_md = strip_md_images(steps_md)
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


def is_good_for_kid(tags):
    return "kid_friendly" in (tags.get("suitability") or [])


def is_good_for_pregnancy(tags):
    return "pregnancy_safe" in (tags.get("suitability") or [])


def is_spicy(tags, dish_name: str):
    taste = tags.get("taste") or []
    if any(t in taste for t in ["辣", "麻", "微辣"]):
        return True
    return any(x in dish_name for x in ["辣", "麻辣"])


def is_lowfat_like(dish_name: str):
    keywords = ["减脂", "低脂", "轻食", "荞麦", "清蒸", "水煮"]
    return any(k in dish_name for k in keywords)


# ====== 场景 A：菜谱教学 ======
def build_teach_recipe_example(dish_name: str, recipe: dict):
    raw = recipe["rawContent"]
    desc = strip_md_images((raw.get("description") or "").strip())
    ingredients = join_ingredients(raw.get("ingredientsAndTools") or "",
                                   raw.get("calculation") or "")
    steps = join_steps(raw.get("steps") or "")
    diff_text = difficulty_to_text(recipe.get("difficulty", 1))

    if not ingredients or not steps:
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
    ingredients_md = strip_md_images(ingredients_md)
    items = extract_markdown_list(ingredients_md)
    cleaned = []
    for it in items:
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
    ingredients_md = strip_md_images(raw.get("ingredientsAndTools") or "")
    steps_md = strip_md_images(raw.get("steps") or "")

    if not ingredients_md or not steps_md:
        return None

    scene_type = None
    user_require = None

    if is_good_for_kid(tags):
        scene_type = "kid_friendly_adjust"
        user_require = "适合 3~8 岁小朋友，清淡少油不过咸"
    elif is_good_for_pregnancy(tags):
        scene_type = "pregnancy_safe_adjust"
        user_require = "适合孕期饮食，注意少辣少生冷，食材卫生安全"
    elif is_spicy(tags, dish_name):
        scene_type = "less_spicy_adjust"
        user_require = "整体保持原本的风味，但把辣度调整为微辣或不辣，更适合大众"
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

    ingredients_list = extract_markdown_list(ingredients_md)
    steps_list = extract_markdown_list(steps_md)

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


# ====== 一些通用闲聊样本 ======
SMALL_TALK_EXAMPLES = [
    {
        "user": "最近学习压力有点大，总感觉一整天都在刷手机又什么都没学进去，有什么办法能慢慢调整吗？",
        "assistant": (
            "可以先不要一下子要求自己 100% 高效，而是从「小目标」开始：\n"
            "1. 先规定每天固定 30 分钟不看手机，只做一件事，比如看书或做题；\n"
            "2. 把任务拆成很小的块，比如一章拆成 3 个小节，每完成一个就打个 ✅；\n"
            "3. 刻意创造一个“学习环境”，比如固定在书桌、关掉推送、带耳机听白噪音；\n"
            "4. 别把自己逼太紧，可以给自己设定一个简单的奖励，比如完成今天计划就看一集番剧。\n"
            "习惯是慢慢养出来的，关键是让自己每天都「有一点点进步」，而不是一口气完美。"
        ),
    },
    {
        "user": "我最近总熬夜打游戏，白天完全没精神，想改但是控制不住，有什么建议？",
        "assistant": (
            "先别急着「突然戒掉」，可以分两步：\n"
            "1. 设一个硬性的“关机时间”，比如晚上 11 点，无论玩得多嗨都先停下来；\n"
            "2. 把最重要的事情放到晚上打游戏之前完成，比如锻炼 20 分钟或看书 30 分钟，"
            "让自己先有一点“完成感”，再去娱乐。\n"
            "另外可以尝试把游戏时间慢慢往前挪、总时长逐渐缩短，让身体习惯早点休息，"
            "不要一开始就给自己定一个完全做不到的目标。"
        ),
    },
    {
        "user": "我想开始练习做饭，但是之前几乎没下过厨房，有建议从什么类型的菜开始练吗？",
        "assistant": (
            "可以从以下几类入门：\n"
            "1. 「一锅端」类：比如番茄鸡蛋面、蔬菜炖鸡，一口锅搞定，难度低；\n"
            "2. 「炒菜基础款」：青椒炒肉、蒜蓉西兰花，主要练习切菜和火候；\n"
            "3. 「汤/粥」：例如玉米胡萝卜排骨汤、小米南瓜粥，容错率高。\n"
            "刚开始别追求完美造型，先保证：熟、能吃、味道顺口，就已经很不错了。"
        ),
    },
    {
        "user": "可以给我推荐几种适合在家办公时提神的健康小零食吗？",
        "assistant": (
            "可以考虑这些：\n"
            "1. 坚果少量混合：核桃、腰果、杏仁，注意总量控制；\n"
            "2. 切好的水果搭配无糖酸奶；\n"
            "3. 胡萝卜条、黄瓜条，蘸一点点低脂酸奶酱；\n"
            "4. 无糖茶饮，比如绿茶、乌龙茶；\n"
            "避免高糖饼干、含糖饮料，这些会让血糖先升后降，反而更困。"
        ),
    },
    {
        "user": "我每天对着电脑十几个小时，脖子和肩膀特别酸，有什么日常可以缓解的方法吗？",
        "assistant": (
            "可以从三个方面入手：\n"
            "1. 姿势：尽量让屏幕与眼睛平齐，键盘鼠标在手肘高度附近，靠背坐稳；\n"
            "2. 休息：每 40~50 分钟刻意站起来活动 3~5 分钟，转转脖子、耸肩、伸展手臂；\n"
            "3. 运动：每天增加一点上背部和肩部的力量训练，比如弹力带拉伸、俯身划船这种动作，"
            "长期会对缓解酸痛很有帮助。"
        ),
    },
    {
        "user": "我觉得自己做计划总是很理想，但真正执行时经常完不成，怎么改进？",
        "assistant": (
            "常见的原因是「计划太完美，现实执行不了」。可以试试：\n"
            "1. 把每天计划控制在 3 个关键任务，再多就容易崩；\n"
            "2. 每个任务最好是具体可执行的，比如“看完第 3 章前两小节”，而不是“努力看书”；\n"
            "3. 如果连续几天总完不成，就主动调低目标，而不是一直自责。\n"
            "计划的意义是帮你稳步前进，而不是天天给自己制造挫败感。"
        ),
    },
    {
        "user": "你会推荐早起学习还是熬夜学习？",
        "assistant": (
            "更多还是看你的生物钟：\n"
            "1. 如果你本来就容易早醒、早上头脑比较清醒，那可以尝试固定早起学习；\n"
            "2. 如果你是典型夜猫子，硬逼自己 6 点起床很可能只会变成一天都很困。\n"
            "更重要的是：保证稳定的睡眠时长，比如固定睡满 7 小时，然后在自己状态最好那一段安排高价值任务。"
        ),
    },
    {
        "user": "我有时候会突然对什么都提不起兴趣，啥也不想做，是不是有点问题？",
        "assistant": (
            "偶尔几天这种状态很正常，可能是累了、压力大或者缺乏反馈。\n"
            "你可以先从一点点小动作开始，比如：\n"
            "1. 出门散步 10 分钟，让身体先动起来；\n"
            "2. 做一件非常小但能立刻完成的事，比如收拾桌面、洗杯子；\n"
            "3. 找个朋友简单聊两句，把情绪说出口。\n"
            "如果这种“什么都不想做”的状态持续了好几周，影响到吃饭、睡觉和工作，那建议尽量找专业心理咨询聊一聊。"
        ),
    },
    {
        "user": "能不能帮我想一句简单的每日自我鼓励语？",
        "assistant": (
            "可以试试这样一段：\n"
            "“今天不要求自己做到完美，只要比昨天多前进一步，就已经很棒了。”\n"
            "你也可以写在便利贴上贴在桌子边，每天看一眼提醒自己。"
        ),
    },
    {
        "user": "我想培养一个长期的爱好，比如烹饪或者运动，但总是三分钟热度，有什么办法坚持？",
        "assistant": (
            "可以从三个角度来设计：\n"
            "1. 降低门槛：一开始只要求自己每次做 10~15 分钟，而不是一次练两小时；\n"
            "2. 找到乐趣点：比如做饭时拍照发给朋友、给自己做一顿仪式感的晚餐；\n"
            "3. 记录过程：用打卡 App、手账或者简单表格记录每次练习，让“坚持”这件事变得可见。\n"
            "爱好不是靠意志力硬扛，而是慢慢把它融入生活节奏。"
        ),
    },
]


def main():
    data = load_recipes(RECIPES_DATA_PATH)

    all_examples = []

    dish_items = list(data.items())
    random.shuffle(dish_items)

    for dish_name, recipe in dish_items:
        raw = recipe.get("rawContent") or {}
        if not raw:
            continue

        ex_a = build_teach_recipe_example(dish_name, recipe)
        if ex_a:
            all_examples.append(ex_a)

        ex_b = build_fridge_example(dish_name, recipe)
        if ex_b:
            all_examples.append(ex_b)

        ex_c = build_personalized_example(dish_name, recipe)
        if ex_c:
            all_examples.append(ex_c)

    print(f"✅ 菜谱相关 SFT 样本数：{len(all_examples)}")

    # ====== 追加日常对话样本 ======
    for ex in SMALL_TALK_EXAMPLES:
        all_examples.append({
            "messages": [
                {"role": "user", "content": ex["user"]},
                {"role": "assistant", "content": ex["assistant"]},
            ],
            "meta": {
                "scenario": "small_talk",
                "source": "manual",
            },
        })

    print(f"✅ 加上日常对话后，总样本数：{len(all_examples)}")

    # 写出 jsonl
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"💾 已保存到：{OUTPUT_PATH}")


if __name__ == "__main__":
    main()
