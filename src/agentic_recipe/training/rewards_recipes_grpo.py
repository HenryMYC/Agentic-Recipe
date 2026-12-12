# src/agentic_recipe/training/rewards_recipes_grpo.py
import re
from typing import List, Any, Tuple


# ============ 通用小工具 ============

def _completion_text(c: Any) -> str:
    """
    把 TRL 传进来的 completion 统一成纯文本。
    - 有的版本是 str
    - 有的是 [{"content": "..."}]
    """
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[0], dict) and "content" in c[0]:
        return c[0]["content"]
    return str(c)


def _clip(score: float, lo: float = -1.0, hi: float = 2.0) -> float:
    return max(lo, min(hi, score))


def _len_reward(text: str, low: int, high: int) -> float:
    """
    长度奖励：在 [low, high] 内给 0.5 分，越偏离越扣分，范围大致 [-0.5, 0.5]
    """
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


# ============ 从 prompt 中解析“冰箱食材 + 忌口” ============

TABOO_PREFIXES = ["不吃", "不能吃", "不能加", "少吃", "尽量少吃", "忌", "避免"]


def _parse_pantry_and_taboos_from_prompt(prompt: str) -> Tuple[List[str], List[str]]:
    """
    从 prompt 文本中解析：
    - 冰箱现有食材：位于 “【冰箱现有食材】 xxx” 段落
    - 饮食禁忌：位于 “饮食禁忌：xxx。” 一行

    返回：
    (pantry_ingredients: List[str], taboo_foods: List[str])
    taboo_foods 为“核心食材名”，例如 ["牛肉", "花生"]。
    """
    pantry: List[str] = []
    taboos: List[str] = []

    # 1）冰箱现有食材
    # 匹配 "【冰箱现有食材】" 后面到下一个空行或下一个 "【" 段落
    m = re.search(r"【冰箱现有食材】\s*(.+?)(?:\n\s*\n|【|$)", prompt, flags=re.S)
    if m:
        text = m.group(1).strip()
        # 按顿号/逗号/空格切分
        parts = re.split(r"[、，,。\s]+", text)
        pantry = [p.strip() for p in parts if p.strip()]

    # 2）饮食禁忌
    m2 = re.search(r"饮食禁忌：(.+?)[。\n]", prompt)
    if m2:
        raw = m2.group(1)
        parts = re.split(r"[、，,和及/]+", raw)
        for t in parts:
            t = t.strip()
            if not t:
                continue
            # 去掉前缀（不吃牛肉 → 牛肉）
            for pre in TABOO_PREFIXES:
                if t.startswith(pre):
                    t = t[len(pre):]
                    break
            # 去掉结尾“等食物/食物/等”
            t = re.sub(r"(等食物|食物|等)$", "", t)
            t = t.strip()
            if t:
                taboos.append(t)

    return pantry, taboos


def _ingredient_usage_reward(text: str, pantry: List[str]) -> float:
    """
    食材利用率奖励：
    - 看回答里出现了多少“冰箱已有食材”
    - 按匹配比例给 [-0.5, 0.5]
    """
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
    """
    忌口奖励：
    - 如果回答里出现任一 taboo 食材 → 强惩罚 -0.8
    - 如果完全没有出现 → 小奖励 +0.3
    """
    if not taboos:
        return 0.0

    for t in taboos:
        if t and t in text:
            return -0.8
    return 0.3


# ============ 场景判断（按照 prompt 中的任务标签） ============

def _scenario_from_prompt(prompt: str) -> str:
    if "[任务类型=PLAN_DAYS]" in prompt:
        return "plan_days"
    if "[任务类型=TODAY_MENU]" in prompt:
        return "today_menu"
    if "[任务类型=MAKE_HEALTHIER]" in prompt:
        return "make_healthier"
    if "[任务类型=RAG_QA]" in prompt:
        return "rag_qa"
    # 兜底：看内容猜一下
    if "改良要点" in prompt or "改良后菜谱" in prompt:
        return "make_healthier"
    if "菜谱片段" in prompt:
        return "rag_qa"
    return "plan_days"


# ============ 四种场景的结构/内容奖励 ============

def _reward_plan_or_today(text: str, pantry: List[str], taboos: List[str]) -> float:
    """
    场景 A/B：多天晚餐规划 + 今日菜单
    - 结构：多天/多餐、用料 + 做法
    - 加上：食材利用率 + 忌口检查
    """
    score = 0.0

    # 结构：表格 / “第几天”/列表 之类
    if "|" in text or "第1天" in text or "第 1 天" in text or "第一天" in text:
        score += 0.6

    # 提到用料/食材
    if any(k in text for k in ["用料", "主要用料", "食材"]):
        score += 0.3

    # 提到做法/步骤
    if any(k in text for k in ["做法", "步骤"]):
        score += 0.3

    # 合理长度
    score += _len_reward(text, low=400, high=2200)

    # 食材利用率
    score += _ingredient_usage_reward(text, pantry)

    # 忌口检查
    score += _taboo_reward(text, taboos)

    return _clip(score)


def _reward_make_healthier(text: str) -> float:
    """
    场景 C：菜谱健康改良
    """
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
    """
    场景 D：RAG + 问答
    """
    score = 0.0

    if any(k in text for k in ["根据上述", "根据以上", "根据给定", "根据上面的菜谱", "从这些菜谱"]):
        score += 0.6

    if any(k in text for k in ["菜谱", "做法", "步骤", "这道菜"]):
        score += 0.4

    if any(k in text for k in ["无法确定", "看不出来", "没有给出", "资料中没有说明"]):
        score += 0.3

    score += _len_reward(text, low=200, high=1200)

    return _clip(score)


# ============ 对外暴露：总 reward 函数 ============

def recipe_reward(
    completions: List[Any],
    prompts: List[str],
    **kwargs,
) -> List[float]:
    """
    多场景 GRPO 奖励函数入口。

    TRL 会以：
        reward_fn(completions: List[str or messages], prompts: List[str], **kwargs)
    的形式调用我们。

    这里我们：
    1. 根据 prompt 判断场景；
    2. 对 PLAN_DAYS / TODAY_MENU 额外解析“冰箱食材 + 忌口”用来打分；
    3. 返回与 completions 等长的 reward 列表。
    """
    rewards: List[float] = []

    # 有些版本可能不传 prompts（极少见），做个兜底
    if prompts is None:
        prompts = [""] * len(completions)

    # 通常 completions 和 prompts 等长；如果不等长，按最小长度截断
    n = min(len(completions), len(prompts))

    for i in range(n):
        comp = completions[i]
        prompt = prompts[i]

        text = _completion_text(comp)
        scenario = _scenario_from_prompt(prompt)

        pantry: List[str] = []
        taboos: List[str] = []

        # 只有规划/菜单场景需要解析冰箱食材 & 忌口
        if scenario in ("plan_days", "today_menu"):
            pantry, taboos = _parse_pantry_and_taboos_from_prompt(prompt)

        if scenario in ("plan_days", "today_menu"):
            r = _reward_plan_or_today(text, pantry, taboos)
        elif scenario == "make_healthier":
            r = _reward_make_healthier(text)
        elif scenario == "rag_qa":
            r = _reward_rag_qa(text)
        else:
            # 兜底：只给长度奖励，防止出 NaN
            r = _len_reward(text, low=200, high=1500)

        rewards.append(float(r))

    # 如果 completions 比 prompts 长（极少数情况），剩下的用兜底长度分
    for j in range(n, len(completions)):
        text = _completion_text(completions[j])
        rewards.append(float(_len_reward(text, low=200, high=1500)))

    return rewards
