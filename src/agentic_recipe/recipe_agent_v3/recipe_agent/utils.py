# -*- coding: utf-8 -*-
"""
Utilities: robust JSON extraction, regex slot parsing, simple intent heuristics, text helpers.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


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
_INFO_HINT_RE = re.compile(r"(不吃|不能吃|过敏|忌口|无忌口|没有忌口|都能吃|冰箱里|家里有|只有|现有|食材)", re.I)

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
    m = re.search(r"(?:冰箱里|家里|现有|只有|就这些|就这点|食材)?(?:主要)?(?:有|只有)\s*[:：]?\s*([^\n。！？!?\r]+)", t)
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


def parse_taboos(text: str) -> List[str]:
    """
    Extract taboos from patterns: 不吃/不能吃/过敏/忌...
    """
    t = (text or "").strip()
    taboos: List[str] = []
    for pat in [r"不吃([^，,。;；\n]+)", r"不能吃([^，,。;；\n]+)", r"过敏([^，,。;；\n]+)", r"忌([^，,。;；\n]+)", r"避免([^，,。;；\n]+)"]:
        for m in re.finditer(pat, t):
            seg = (m.group(1) or "").strip()
            parts = re.split(r"[、，,和及/\s]+", seg)
            for p in parts:
                p = (p or "").strip()
                if not p:
                    continue
                p = re.sub(r"(相关.*|之类.*|等.*)$", "", p).strip()
                if not p or len(p) > 12:
                    continue
                taboos.append(p)
    return dedup_keep_order(taboos)


def says_no_taboos(text: str) -> bool:
    return bool(re.search(r"(没有忌口|无忌口|都能吃)", text or ""))


def wants_new_from_text(text: str) -> bool:
    return bool(re.search(r"(换一批|换个|不要这些|明天|下一顿|再来一套|不同的|别重复|再推荐|更多)", text or ""))
