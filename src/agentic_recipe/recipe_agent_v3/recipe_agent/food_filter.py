# -*- coding: utf-8 -*-
"""
Taboo (diet restriction) matching helpers.

Goal: keep it simple, deterministic, and conservative.
This is NOT a full ontology; it is a practical guardrail.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from ...ingredients import ALIASES, ingredient
from .utils import dedup_keep_order


_ALIASES = {**ALIASES, "鸡胸": "鸡胸肉"}


def canonical_food(item: str) -> str:
    return _ALIASES.get(item, item)


def pantry_food(item: str) -> str:
    return canonical_food(ingredient(item))


# A small synonym map. Extend as needed.
TABOO_SYNONYMS: Dict[str, List[str]] = {
    "番茄": ["番茄", "西红柿"],
    "土豆": ["土豆", "马铃薯", "洋芋"],
    "西兰花": ["西兰花", "西蓝花"],
    "鸡胸肉": ["鸡胸肉", "鸡胸脯肉"],
    "猪肉": [
        "猪肉",
        "五花肉",
        "里脊",
        "梅花肉",
        "猪排",
        "猪蹄",
        "猪肝",
        "猪腰",
        "猪肚",
        "猪血",
        "培根",
        "火腿",
        "腊肠",
        "香肠",
        "猪肉末",
        "肉馅",
        "肉末",
        "叉烧",
        "排骨",  # ambiguous but safer
    ],
    "牛肉": ["牛肉", "牛腩", "牛里脊", "肥牛", "牛排", "牛腱", "牛筋"],
    "羊肉": ["羊肉", "羊排", "羊腿", "羊蝎子", "羊腩"],
    "海鲜": [
        "海鲜",
        "虾",
        "虾仁",
        "蟹",
        "鱼",
        "贝",
        "鱿鱼",
        "章鱼",
        "海参",
        "蛤蜊",
        "扇贝",
        "生蚝",
        "鲍鱼",
        "带鱼",
        "黄花鱼",
        "三文鱼",
        "金枪鱼",
        "鳕鱼",
        "鱼籽",
    ],
    "花生": ["花生", "花生酱"],
    "乳制品": ["牛奶", "奶油", "黄油", "芝士", "奶酪", "酸奶", "乳酪", "炼乳"],
    "鸡蛋": ["鸡蛋", "蛋清", "蛋黄", "鹌鹑蛋"],
    "辣": ["辣椒", "小米椒", "朝天椒", "剁椒", "郫县豆瓣", "豆瓣酱", "辣酱", "麻辣", "火锅底料"],
}


def expand_taboos(taboos: Sequence[str]) -> List[str]:
    """
    Expand taboo items into keyword list used for substring matching.
    If taboo is unknown, keep itself as keyword.
    """
    kws: List[str] = []
    for t in taboos:
        t = canonical_food((t or "").strip())
        if not t:
            continue
        kws.append(t)
        if t in TABOO_SYNONYMS:
            kws.extend(TABOO_SYNONYMS[t])
        else:
            # basic normalization: map common aliases
            if t in {"猪", "猪肉类"}:
                kws.extend(TABOO_SYNONYMS["猪肉"])
            elif t in {"牛", "牛肉类"}:
                kws.extend(TABOO_SYNONYMS["牛肉"])
            elif t in {"羊", "羊肉类"}:
                kws.extend(TABOO_SYNONYMS["羊肉"])
    return dedup_keep_order(kws)


def text_hits_keywords(text: str, keywords: Sequence[str]) -> List[str]:
    t = (text or "").strip()
    hits: List[str] = []
    for kw in keywords:
        if kw and kw in t:
            hits.append(kw)
    return hits


def candidate_violates_taboos(
    candidate: dict, taboos: Sequence[str], exceptions=None
) -> Tuple[bool, List[str]]:
    """
    Check a retrieved candidate dict (with 'ingredients' and 'steps') against taboos.
    Returns (violates, hits).
    """
    if not taboos:
        return (False, [])

    keywords = []
    for taboo in taboos:
        # Exceptions only narrow one category. An independent restriction still applies.
        allowed = (exceptions or {}).get(canonical_food(taboo), [])
        keywords.extend(k for k in expand_taboos([taboo]) if not any(x in k for x in allowed))
    ing_text = " ".join(candidate.get("ingredients") or [])
    step_text = " ".join(candidate.get("steps") or [])
    all_text = " ".join([candidate.get("name") or "", candidate.get("dish") or "", ing_text, step_text])

    hits = text_hits_keywords(all_text, keywords)
    return (len(hits) > 0, hits)


def filter_candidates_by_taboos(
    cands: List[dict], taboos: Sequence[str], exceptions=None
) -> Tuple[List[dict], List[Tuple[int, List[str]]]]:
    """
    Filter out candidates that violate taboos.
    Returns (kept, removed_info) where removed_info is list of (recipe_id, hits).
    """
    kept: List[dict] = []
    removed: List[Tuple[int, List[str]]] = []
    for c in cands:
        violates, hits = candidate_violates_taboos(c, taboos, exceptions)
        if violates:
            removed.append((int(c.get("recipe_id", -1)), hits))
            continue
        kept.append(c)
    return kept, removed
