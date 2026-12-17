# -*- coding: utf-8 -*-
"""
Utilities: robust JSON extraction, regex slot parsing, simple intent heuristics, text helpers.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Set


# -------------------------
# Robust JSON extraction
# -------------------------

_CODE_FENCE_RE = re.compile(r"```(?:json)?", re.I)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.I | re.S)


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks if present."""
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def json_extract_first_obj(text: str) -> Optional[str]:
    """
    Extract the first balanced JSON object {...} from model output.

    - tolerates ```json fences
    - tolerates extra text before/after JSON
    - tolerates <think> blocks
    """
    if not text:
        return None
    s = strip_think(text)
    s = _CODE_FENCE_RE.sub("", s).replace("```", "").strip()

    start = s.find("{")
    if start < 0:
        return None

    depth = 0
    for i in range(start, len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1].strip()
    return None


def safe_load_json_obj(text: str) -> Optional[Dict[str, Any]]:
    js = json_extract_first_obj(text)
    if not js:
        return None
    try:
        obj = json.loads(js)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


# -------------------------
# Text helpers
# -------------------------


def dedup_keep_order(xs: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for x in xs:
        x = (x or "").strip()
        if not x or x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def join_cn_list(xs: Sequence[str], empty: str = "（无）") -> str:
    xs2 = [x.strip() for x in xs if (x or "").strip()]
    return "、".join(xs2) if xs2 else empty


# -------------------------
# Regex slot extractors (fallbacks)
# -------------------------

# Common patterns that mean the user is asking for something (not merely providing info)
_ASK_HINT_RE = re.compile(
    r"(怎么做|如何做|做法|步骤|教程|菜谱|配菜单|推荐|做什么菜|能做什么|可以做什么|吃什么|怎么吃|"
    r"减脂|控糖|低脂|低糖|低碳|高蛋白|少油|少盐|健康|热量|卡路里|"
    r"从菜谱库|从数据库|检索|RAG|引用|依据|证据)",
    re.I,
)

# Provide-info patterns
_INFO_HINT_RE = re.compile(
    r"(不吃|不能吃|过敏|忌口|无忌口|没有忌口|都能吃|冰箱里|家里有|只有|现有|食材)", re.I
)

# Greeting/exit handled elsewhere


def looks_like_provide_info(text: str) -> bool:
    """
    Heuristic: the message mainly provides constraints / pantry, without asking for a new task.
    """
    t = (text or "").strip()
    if not t:
        return False
    if _ASK_HINT_RE.search(t):
        return False
    return bool(_INFO_HINT_RE.search(t))


def parse_ingredient_list(text: str) -> List[str]:
    """
    Try to extract ingredient list from natural phrases.
    Conservative: prefer short noun-like items.
    """
    t = (text or "").strip()

    # If user says "冰箱里有: 牛肉、土豆"
    m = re.search(
        r"(?:冰箱里|家里|现有|只有|就这些|就这点|食材)?(?:主要)?(?:有|只有)\s*[:：]?\s*([^\n。！？!?\r]+)",
        t,
    )
    seg = m.group(1) if m else t

    # split
    parts = re.split(r"[、，,;；|\s]+|和|以及|还有|再加", seg)
    out: List[str] = []
    for p in parts:
        p = (p or "").strip()
        if not p:
            continue
        # remove question tails
        p = re.sub(r"(可以做什么.*|能做什么.*|有什么推荐.*|做什么菜.*|怎么办.*|怎么做.*)$", "", p).strip()
        # filter too long / sentence-like
        if not p or len(p) > 12:
            continue
        # filter generic words
        if p in {"食材", "东西", "材料", "一些", "家常", "晚餐", "午餐", "早餐", "晚饭", "午饭"}:
            continue
        out.append(p)
    return dedup_keep_order(out)


# A restriction can precede or follow the object. Never treat "不要这个" as an ingredient.
_RESTRICT = re.compile(
    r"不能(?:吃|放|加)|不要(?:吃|放|加)?|不吃|不放|不加|避免|忌口(?:是|有)?|忌(?!口)|禁用"
)
_FOOD_LIST = re.compile(rf"[、和及/\s]+|也(?={_RESTRICT.pattern})")


def join_food_lists(text: str) -> str:
    """Allow commas within explicit food lists, without absorbing the next request."""
    if not re.search("[，,]", text):
        return text
    from ...knowledge.constraints import VOCAB

    def known(value):
        return all(word.strip() in VOCAB for word in re.split("[、和及/]", value.strip()))

    def join(match):
        parts = []
        for part in re.split("[，,]", match[0]):
            if parts:
                prior = parts[-1].strip()
                cue = re.search(rf"(?:{_RESTRICT.pattern}|喜欢|偏爱|过敏原是)\s*[:：]?\s*(.+)$", prior)
                allergy = re.search(r"对(.+)$", prior)
                item = part.strip()
                if (cue and known(cue[1]) and known(item)) or (
                    allergy and known(allergy[1]) and known(item.removesuffix("过敏"))
                ):
                    parts[-1] = prior + "、" + item
                    continue
            parts.append(part)
        return "，".join(parts)

    return re.sub(r"[^。；;！？!?\n]+", join, text)


def parse_taboos(text: str) -> List[str]:
    items = []
    for part in re.split(r"[，,。；;！？!?\n]", text or ""):
        part = part.strip()
        if says_no_taboos(part):
            continue
        # "我对花生过敏" and "花生过敏" have an object before the cue.
        allergy = re.search(r"对(.+?)过敏", part) or re.match(r"我?(.+?)过敏", part)
        postfix = re.fullmatch(r"(.+?)(?:我|还是|也)?(?:不吃|不能吃)了?", part)
        if postfix:
            obj = postfix[1]
        elif allergy and not part.startswith(("过敏", "我过敏")):
            obj = allergy[1]
        else:
            cue = re.search(rf"(?:{_RESTRICT.pattern}|过敏(?:原)?(?:是)?)\s*[:：]?\s*(.+)", part)
            if not cue:
                continue
            obj = cue[1]
        obj = re.split(r"请|帮我|给我|推荐|换一个|怎么做|能做什么|做什么菜|家里有", obj)[0]
        for word in _FOOD_LIST.split(obj):
            word = _RESTRICT.sub("", word).strip(" ：:！!。")
            word = re.sub(r"(相关.*|之类.*|等.*|了)$", "", word)
            if word and word not in {"这个", "这些", "这道", "没有", "无", "重复"} and len(word) <= 16:
                items.append(word)
    return dedup_keep_order(items)


def says_no_taboos(text: str) -> bool:
    return bool(re.search(r"(没(?:有)?忌口|无忌口|都能吃|没有过敏|不过敏)", text or ""))


def wants_new_from_text(text: str) -> bool:
    return bool(re.search(r"(换一批|换个|不要这些|再来一套|不同的|别重复|再推荐|更多)", text or ""))
