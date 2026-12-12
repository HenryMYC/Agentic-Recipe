import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List

# ================== 路径配置 ==================
# 清洗后的菜谱数据，每行一条 JSON（至少包含 recipeIngredient / recipeInstructions）
CLEAN_FRIDGE_PATH = Path(r"E:\Agentic recipe\fridge_ingredient_vocab_clean.txt")
CLEAN_RECIPES_PATH = Path(r"E:\Agentic recipe\clean_recipes.jsonl")
# 输出 GRPO prompt 文件
OUTPUT_PATH = Path(r"E:\Agentic recipe\grpo_prompts_500.jsonl")

TOTAL_PROMPTS = 500
MAX_RECIPES_FOR_ING_POOL = 80000   # 用多少条菜谱构建“冰箱食材池”
MAX_RECIPES_FOR_CONTEXT = 20000    # 用多少条菜谱作为 RAG 片段候选

random.seed(42)

# ================== 食材名清洗 ==================

# 量词/单位关键词
MEASURE_WORDS = [
    "克", "千克", "公斤", "斤", "两",
    "g", "G", "kg", "KG",
    "ml", "mL", "ML", "毫升", "升", "L",
    "大勺", "小勺", "勺", "勺子", "匙", "汤匙", "茶匙", "一小勺",
    "杯", "碗", "盘", "碟", "一半", "半", "一瓶", "些许",
    "撮", "滴", "把", "一点点",
    "片", "块", "根", "条", "段", "粒", "颗", "瓣", "只", "个", "头",
    "适量", "少量", "少许", "若干", "适量即可", "适量就好",
]

COOKING_VERBS = [
    "切", "剁", "洗", "冲洗", "去皮", "去头", "去壳", "去籽",
    "腌", "腌制", "焯", "焯水", "炒", "煎", "炸", "煮", "焖", "炖",
    "拌", "倒入", "加入", "放入", "撒上", "翻炒", "煮开", "烧开",
    "搅拌", "翻动", "装盘", "出锅", "盛出", "即可食用", "即可", "上桌",
    "适合", "做法", "好吃", "喜欢", "推荐", "非常适合", "懒人",
]

CHN_NUM = "零一二三四五六七八九十百半两俩几多"


def normalize_ingredient_name(raw: str) -> str:
    """
    从乱七八糟的用料描述里，尽量提取出“像食材名的短词”：
    - 去括号和表情 / emoji
    - 删除数字+单位、各种量词
    - 碰到明显是做法的动词就截断
    - 只保留 1~8 字的中文串，含空格/英文/奇怪符号的一律丢掉
    """
    s = str(raw).strip()
    if not s:
        return ""

    # 去掉括号中的备注
    s = re.sub(r"（.*?）|\(.*?\)", "", s)

    # 去掉 emoji（所有补充平面字符）
    s = re.sub(r"[\U00010000-\U0010ffff]", "", s)

    # 如果含有句号/问号/感叹号/网址，大概率是句子或注释，直接丢掉
    if any(ch in s for ch in "。！？；;…") or "http" in s:
        return ""

    # 删除 "数字 + 单位" 组合
    units_pattern = "|".join(re.escape(w) for w in MEASURE_WORDS)
    s = re.sub(rf"[0-9{CHN_NUM}]+(\.\d+)?({units_pattern})", "", s)

    # 单独出现的单位/量词也删掉
    for w in MEASURE_WORDS:
        s = s.replace(w, "")

    # 删除英文（绝大部分是 g, kg, ml，直接不要）
    s = re.sub(r"[A-Za-z]", "", s)

    # 碰到典型烹饪动词就截断，后面肯定是步骤描述
    verb_positions = [s.find(v) for v in COOKING_VERBS if v in s]
    verb_positions = [p for p in verb_positions if p > 0]
    if verb_positions:
        s = s[:min(verb_positions)]

    # 只保留汉字，其他符号一律干掉
    s = re.sub(r"[^\u4e00-\u9fff]", "", s)

    s = s.strip()

    # 长度过滤：太长/太短/全是数字类字符就丢
    if len(s) == 0 or len(s) > 8:
        return ""

    # 如果是纯中文数字（"一二三" 这种），没有意义
    if all(ch in CHN_NUM for ch in s):
        return ""

    return s

def load_ingredient_pool(recipes_path: Path, max_recipes: int = 80000) -> List[str]:
    names = set()
    with recipes_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_recipes:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for ing in rec.get("recipeIngredient", []):
                name = normalize_ingredient_name(ing)
                # 再过滤一次：长度 1 的只保留常见食材字，比如“盐、油、糖、葱、姜、蒜”
                if len(name) == 1 and name not in "盐油糖葱姜蒜米面":
                    continue
                if name:
                    names.add(name)
    print(f"✅ 食材池大小: {len(names)}")
    print(random.sample(list(names), 100))
    return sorted(names)

def load_ingredient_pool_txt(recipes_path: Path):
    names = set()
    with recipes_path.open("r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w:
                names.add(w)
    print(f"✅ 食材池大小: {len(names)}")
    print(random.sample(list(names), 100))
    return sorted(names)



def load_recipes_for_context(recipes_path: Path, max_recipes: int = MAX_RECIPES_FOR_CONTEXT) -> List[Dict[str, Any]]:
    recipes = []
    with recipes_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_recipes:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("recipeInstructions"):
                recipes.append(rec)
    print(f"✅ 加载 RAG 上下文候选菜谱：{len(recipes)} 条")
    return recipes

def load_recipes_for_context_txt(recipes_path: Path, max_recipes: int = MAX_RECIPES_FOR_CONTEXT) -> List[Dict[str, Any]]:
    recipes = []
    with recipes_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_recipes:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("recipeInstructions"):
                recipes.append(rec)
    print(f"✅ 加载 RAG 上下文候选菜谱：{len(recipes)} 条")
    return recipes

# ================== 画像 & 场景构造 ==================
import random
from typing import Dict, Any

def build_family_profile():
    # 先抽家庭类型
    family_type = ["young_couple", "with_kid", "with_elder", "single_youth"]
    weights = [0.25, 0.25, 0.3, 0.2]
    family_type = random.choices(family_type, weights=weights, k=1)[0]

    if family_type == "with_elder":
        members = "五口之家（老人+夫妻+孩子）"
        goal = random.choice(["清淡饮食", "控糖", "低盐", "心血管健康"])
        preference = random.choice(["偏清淡", "稍微吃点辣", "不吃辣"])
        taboos = random.sample(
            ["不能吃太油腻", "不能吃太辣", "少吃红肉", "少盐", "不能吃太硬的食物"],
            k=2
        )

    elif family_type == "with_kid":
        members = "三口之家（有一个上小学的孩子）"
        goal = random.choice(["均衡营养", "健康饮食", "控制零食"])
        preference = random.choice(["清淡为主", "略微偏甜", "不太吃辣"])
        taboos = random.sample(
            ["不吃太辣", "少油炸", "少饮料", "控制糖分"],
            k=2
        )

    elif family_type == "single_youth":
        members = "一个人住（上班族）"
        goal = random.choice(["减脂", "简单好做", "多蔬菜", "增肌"])
        preference = random.choice(["爱吃辣", "偏清淡", "重口味"])
        taboos = random.sample(
            ["不吃牛肉", "不吃猪肉", "不能吃海鲜", "乳糖不耐受", "不能吃花生"],
            k=1
        )

    else:  # young_couple
        members = "两个人（年轻夫妻）"
        goal = random.choice(["减脂", "均衡营养", "增肌", "清淡饮食"])
        preference = random.choice(["爱吃辣", "偏清淡", "口味适中"])
        taboos = random.sample(
            ["不吃牛肉", "不吃羊肉", "不能吃海鲜", "不能吃花生", "少油少盐"],
            k=1
        )

    return {
        "members": members,
        "goal": goal,
        "preference": preference,
        "taboos": taboos,
    }

# 预设更合理的家庭画像，避免极端组合
PROFILE_PRESETS = [
    {"members": "两个人（年轻夫妻）", "goal": "减脂", "preference": "偏清淡", "taboos": ["少油少盐"]},
    {"members": "两个人（年轻夫妻）", "goal": "增肌", "preference": "爱吃酸甜", "taboos": ["少油少盐"]},
    {"members": "两个人（年轻夫妻）", "goal": "控糖", "preference": "偏清淡", "taboos": ["不喝含糖饮料"]},
    {"members": "两个人（老人）", "goal": "清淡饮食", "preference": "偏清淡", "taboos": ["少油少盐", "不吃生冷"]},
    {"members": "两个人（老人）", "goal": "控糖", "preference": "偏清淡", "taboos": ["少油少盐", "不吃油炸"]},
    {"members": "三口之家（有一个上小学的孩子）", "goal": "均衡营养", "preference": "爱吃酸甜", "taboos": ["少辣", "少油"]},
    {"members": "三口之家（有一个上小学的孩子）", "goal": "清淡饮食", "preference": "偏清淡", "taboos": ["少盐", "少辣"]},
    {"members": "五口之家（老人+夫妻+孩子）", "goal": "均衡营养", "preference": "偏清淡", "taboos": ["少油少盐"]},
    {"members": "一个人住（上班族）", "goal": "减脂", "preference": "偏清淡", "taboos": ["少油少盐"]},
    {"members": "一个人住（上班族）", "goal": "增肌", "preference": "适度微辣", "taboos": ["少油"]},
]


# def random_family_profile() -> Dict[str, Any]:
#     return random.choice(PROFILE_PRESETS)

def random_family_profile() -> Dict[str, Any]:
    return build_family_profile()


def format_profile(profile: Dict[str, Any]) -> str:
    return (
        f"家庭成员：{profile['members']}；\n"
        f"整体饮食目标：{profile['goal']}；\n"
        f"口味偏好：{profile['preference']}；\n"
        f"饮食禁忌：{'、'.join(profile['taboos'])}。"
    )


def format_pantry(ingredients: List[str]) -> str:
    return "、".join(ingredients)


def format_recipe_as_context(rec: Dict[str, Any]) -> str:
    name = rec.get("dish") or rec.get("name") or "未知菜名"
    ings = "；".join(rec.get("recipeIngredient", [])[:10])
    steps = "；".join(rec.get("recipeInstructions", [])[:6])
    return (
        f"菜名：{name}\n"
        f"用料：{ings}\n"
        f"做法步骤（节选）：{steps}"
    )


# ================== 四类场景 prompt 模板 ==================

def make_prompt_plan_days(profile: Dict[str, Any], pantry: List[str], days: int) -> str:
    return f"""[任务类型=PLAN_DAYS]
你是一名专业的家庭营养师兼大厨，需要根据用户情况和冰箱食材规划家庭菜单。

【家庭信息】
{format_profile(profile)}

【冰箱现有食材】
{format_pantry(pantry)}

【规划需求】
请帮我规划未来 {days} 天的晚餐菜单，每天推荐 2~3 道菜。要求：
1. 尽量优先使用冰箱里已有的食材，减少浪费；
2. 严格遵守饮食禁忌，不要出现禁忌中的食材；
3. 尽量符合“{profile['goal']}”这个饮食目标；
4. 每道菜简单说明主要用料和做法要点。

请用 Markdown 表格输出结果，列出「第几天 / 菜名 / 主要用料 / 做法要点」四列。
"""


def make_prompt_today_menu(profile: Dict[str, Any], pantry: List[str]) -> str:
    return f"""[任务类型=TODAY_MENU]
你是一名家庭厨师，需要根据现有食材设计今天的菜单。

【家庭信息】
{format_profile(profile)}

【冰箱现有食材】
{format_pantry(pantry)}

【任务说明】
请为今天设计一份菜单，包含：
- 一顿晚餐（2~3 道菜），或者「早/中/晚」三餐简单安排；
- 优先使用冰箱里的食材，如需补充只用常见调味料；
- 尽量符合「{profile['goal']}」这个饮食目标；
- 不要使用饮食禁忌中的食材。

输出格式：
1. 先用一段简短文字总体说明设计思路；
2. 然后按餐次列出菜名、主要用料、简单做法步骤（每道 3~5 步以内）。
"""


def make_prompt_make_healthier(recipe_text: str, goal: str) -> str:
    return f"""[任务类型=MAKE_HEALTHIER]
下面是一道菜的原始菜谱，请你把它改良成更加符合「{goal}」的版本。

【原始菜谱】
{recipe_text}

【改良要求】
1. 明确指出需要调整的地方（如油量、烹饪方式、糖/盐的使用等）；
2. 给出改良后的完整菜谱，包括「用料」和「做法步骤」；
3. 在保证安全和口味的前提下，解释每一处调整的健康理由。

输出格式：
- 先列出「改良要点」的项目符号列表；
- 再给出「改良后菜谱：用料 / 做法步骤」两部分。
"""


def make_prompt_rag_qa(context_snippets: List[str], question: str) -> str:
    ctx = "\n\n---\n\n".join(context_snippets)
    return f"""[任务类型=RAG_QA]
你是一名菜谱助手，需要严格基于给定的菜谱片段回答用户问题。

【菜谱片段（来自知识库检索结果）】
{ctx}

【用户问题】
{question}

【回答要求】
1. 回答必须主要依据上面的菜谱片段，不要胡编乱造；
2. 如果片段中没有明确信息，可以说明「根据给定信息无法确定」，不要乱猜；
3. 回答时可以引用或概括菜谱中的关键步骤或用料。

请用一段通顺的中文详细回答上述问题。
"""


def random_health_question() -> str:
    return random.choice([
        "这道菜整体上适合正在减脂的人吗？哪些地方不太健康？",
        "如果家里有人需要控糖，这道菜需要做哪些调整？",
        "这道菜适合小朋友吃吗？有没有需要注意的地方？",
        "这道菜的做法里，哪些步骤有助于锁住营养？",
    ])


def random_cooking_question() -> str:
    return random.choice([
        "为什么这道菜谱里要先焯水再炒？如果省略这一步会怎样？",
        "这里建议‘大火快炒’，这个步骤背后的原因是什么？",
        "这道菜有什么关键的火候或时间控制点？",
        "如果没有不粘锅，这道菜该怎么调整做法？",
    ])


# ================== 主函数：生成多场景 GRPO prompts ==================

def build_grpo_prompts():
    #ingredient_pool = load_ingredient_pool(CLEAN_RECIPES_PATH, MAX_RECIPES_FOR_ING_POOL)
    #recipes_for_ctx = load_recipes_for_context(CLEAN_RECIPES_PATH, MAX_RECIPES_FOR_CONTEXT)

    ingredient_pool = load_ingredient_pool_txt(CLEAN_FRIDGE_PATH)
    recipes_for_ctx = load_recipes_for_context(CLEAN_RECIPES_PATH, MAX_RECIPES_FOR_CONTEXT)

    scenarios = ["plan_days", "today_menu", "make_healthier", "rag_qa"]
    scen_weights = [0.2, 0.3, 0.3, 0.2]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as out_f:
        for i in range(TOTAL_PROMPTS):
            scenario = random.choices(scenarios, weights=scen_weights, k=1)[0]
            profile = random_family_profile()
            pantry = random.sample(ingredient_pool, k=random.randint(7, 14))

            if scenario == "plan_days":
                days = random.choice([2, 3])
                prompt = make_prompt_plan_days(profile, pantry, days)
            elif scenario == "today_menu":
                prompt = make_prompt_today_menu(profile, pantry)
            elif scenario == "make_healthier":
                rec = random.choice(recipes_for_ctx)
                recipe_text = format_recipe_as_context(rec)
                goal = random.choice(["减脂", "增肌", "控糖", "清淡饮食"])
                prompt = make_prompt_make_healthier(recipe_text, goal)
            else:  # rag_qa
                ctx_recs = random.sample(recipes_for_ctx, k=random.randint(1, 3))
                ctx_snippets = [format_recipe_as_context(r) for r in ctx_recs]
                q = random.choice([random_health_question(), random_cooking_question()])
                prompt = make_prompt_rag_qa(ctx_snippets, q)

            item = {
                "id": i,
                "scenario": scenario,
                "prompt": prompt,
            }
            json.dump(item, out_f, ensure_ascii=False)
            out_f.write("\n")

    print(f"🎯 已生成多场景 GRPO prompt：{TOTAL_PROMPTS} 条，保存于 {OUTPUT_PATH}")


if __name__ == "__main__":
    build_grpo_prompts()
