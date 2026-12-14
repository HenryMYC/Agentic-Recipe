# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple


_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)
_STEP_LEADING_NO_RE = re.compile(r"^\s*(\d+)[、\.\)]\s*")
_MULTI_WS_RE = re.compile(r"[ \t\u3000]+")


def _clean_text(s: str) -> str:
    s = (s or "").strip()
    s = _CODE_FENCE_RE.sub("", s).strip()
    return s


def _extract_json_candidate(text: str) -> Optional[str]:
    """
    Best-effort: find the first {...} block.
    """
    t = _clean_text(text)
    if not t:
        return None

    # Fast path
    if t.startswith("{") and t.endswith("}"):
        return t

    # Try locate first '{' and last '}'
    i = t.find("{")
    j = t.rfind("}")
    if i != -1 and j != -1 and j > i:
        return t[i : j + 1]

    return None


def try_parse_agent_json(text: str) -> Optional[Dict[str, Any]]:
    cand = _extract_json_candidate(text)
    if not cand:
        return None
    try:
        obj = json.loads(cand)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    if "dishes" not in obj or not isinstance(obj.get("dishes"), list):
        return None
    return obj


def _norm_one_line(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    # collapse whitespace (keep Chinese)
    s = _MULTI_WS_RE.sub(" ", s)
    # trim ugly inner newlines
    s = re.sub(r"\s*\n\s*", "；", s)
    s = re.sub(r"；{2,}", "；", s)
    s = s.strip("； ")
    return s


def _normalize_ingredients(items: List[str]) -> List[Tuple[Optional[str], List[str]]]:
    """
    Turn flat ingredient list into sections.
    Example:
      ["酱汁：", "1勺生抽", "2勺醋", "材料", "鸡翅"]
    -> [(title="酱汁", [...]), (title=None, [...])]
    """
    sections: List[Tuple[Optional[str], List[str]]] = []
    cur_title: Optional[str] = None
    cur_items: List[str] = []

    def flush():
        nonlocal cur_title, cur_items
        cleaned = [x for x in ( _norm_one_line(i) for i in cur_items ) if x]
        if cleaned:
            sections.append((cur_title, cleaned))
        cur_title = None
        cur_items = []

    for raw in items or []:
        s = (raw or "").strip()
        if not s:
            continue

        # common noise tokens
        if s in {"材料", "材料：", "食材", "食材："}:
            continue

        # treat short "xxx：" as section title
        if len(s) <= 12 and s.endswith(("：", ":")):
            flush()
            cur_title = s[:-1].strip() or None
            continue

        cur_items.append(s)

    flush()
    if not sections:
        return [(None, [])]
    return sections


def _normalize_steps(steps: List[str]) -> List[str]:
    out: List[str] = []
    for raw in steps or []:
        s = _norm_one_line(raw)
        if not s:
            continue
        s = _STEP_LEADING_NO_RE.sub("", s).strip()
        if s:
            out.append(s)
    return out


def render_dishes_text(obj: Dict[str, Any]) -> str:
    dishes = obj.get("dishes") or []
    if not dishes:
        return "我没有检索到合适的菜谱。你可以换个关键词，或补充主要食材/忌口。"

    lines: List[str] = []
    lines.append(f"🍽️ 为你整理了 {len(dishes)} 道菜：")
    lines.append("")

    for idx, d in enumerate(dishes, start=1):
        name = (d.get("name") or "（未命名菜谱）").strip()
        reason = (d.get("reason") or "").strip()

        ingredients = d.get("ingredients") if isinstance(d.get("ingredients"), list) else []
        steps = d.get("steps") if isinstance(d.get("steps"), list) else []

        ing_sections = _normalize_ingredients([str(x) for x in ingredients])
        step_list = _normalize_steps([str(x) for x in steps])

        source = f"  ·  来源 #{d['recipe_id']}" if "recipe_id" in d else ""
        lines.append(f"【{idx}】{name}{source}")
        if reason:
            lines.append(f"推荐理由：{_norm_one_line(reason)}")

        # ingredients
        lines.append("食材：")
        has_any_ing = False
        for title, its in ing_sections:
            if not its:
                continue
            has_any_ing = True
            if title:
                lines.append(f"  - {title}")
                for it in its:
                    lines.append(f"    • {it}")
            else:
                for it in its:
                    lines.append(f"  • {it}")
        if not has_any_ing:
            lines.append("  （原始数据未提供明确食材清单）")

        # steps
        lines.append("步骤：")
        if step_list:
            for i, s in enumerate(step_list, start=1):
                lines.append(f"  {i}. {s}")
        else:
            lines.append("  （原始数据未提供明确步骤）")

        lines.append("")  # blank line between dishes

    return "\n".join(lines).rstrip()


def render_assistant_output(resp_text: str) -> str:
    """
    If JSON schema matches, render it; otherwise return as-is.
    """
    obj = try_parse_agent_json(resp_text)
    if obj is None:
        return resp_text
    return render_dishes_text(obj)


def render(raw: str) -> str:
    parsed = try_parse_agent_json(raw)
    if parsed is None:
        return raw
    lines = []
    for dish in parsed["dishes"]:
        lines.append(f"{dish['name']}  ·  来源 #{dish['recipe_id']}  ·  {dish['reason']}")
        lines.append("  食材  " + "、".join(dish["ingredients"]))
        lines.extend(f"  {i}. {step}" for i, step in enumerate(dish["steps"], 1))
    return "\n".join(lines)
