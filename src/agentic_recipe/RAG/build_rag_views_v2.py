# -*- coding: utf-8 -*-
"""
Build RAG datasets from XiaChuFang-like recipe corpus.

Inputs (either):
1) JSON array file: [ {...}, {...}, ... ]  (streamed via ijson)
2) JSONL file: one json object per line

Output (jsonl):
- recipes_store.jsonl      # representative recipes (truth store)
- query_views.jsonl        # short query-views for QueryIndex (HyQE-style)
- recipe_summaries.jsonl   # medium summaries for SummaryIndex
"""

import argparse
import hashlib
import json
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ijson is recommended for huge JSON array
try:
    import ijson  # pip install ijson
except Exception:
    ijson = None

# ----------------------------
# Text cleaning / heuristics
# ----------------------------

IMAGE_MD_RE = re.compile(r"!\[[^\]]*\]\([^\)]*\)")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMOJI_RE = re.compile(
    r"[\U00010000-\U0010ffff]", flags=re.UNICODE
)

MEASURE_WORDS = set([
    "克", "千克", "公斤", "斤", "两", "g", "kg", "ml", "l", "毫升", "升",
    "大勺", "小勺", "勺", "勺子", "匙", "汤匙", "茶匙", "杯", "碗", "盘", "碟",
    "撮", "滴", "把", "片", "块", "根", "条", "段", "粒", "颗", "瓣", "只", "个", "头",
    "适量", "少量", "少许", "若干", "一些", "一点", "一点点", "酌情",
])

CHN_NUM = set(list("零一二三四五六七八九十百千万半两俩几多"))

# 常见“调味/基础辅料”列表：用于提取“核心食材”
CONDIMENT_STOP = set([
    "盐", "糖", "白糖", "冰糖", "鸡精", "味精", "胡椒", "胡椒粉", "花椒", "花椒粉",
    "生抽", "老抽", "酱油", "料酒", "醋", "米醋", "陈醋",
    "香油", "食用油", "油", "葱", "姜", "蒜", "葱姜蒜",
    "淀粉", "玉米淀粉", "面粉", "小苏打", "泡打粉",
    "辣椒", "干辣椒", "辣椒粉", "孜然", "五香粉",
    "清水", "水"
])

COOK_METHOD_HINTS = [
    ("红烧", ["红烧", "烧", "酱", "老抽"]),
    ("清蒸", ["蒸", "清蒸"]),
    ("炖",   ["炖", "煲", "焖", "焖煮"]),
    ("煮",   ["煮", "汆", "水煮"]),
    ("煎炸", ["煎", "炸", "油炸", "煎炸"]),
    ("炒",   ["炒", "爆炒", "翻炒"]),
    ("凉拌", ["凉拌", "拌", "拍"]),
    ("烤",   ["烤", "焗"]),
]

PROMO_BAD_WORDS = ["公众号", "关注我", "VX", "微信", "加群", "私信", "转发", "链接", "淘宝"]


def clean_text(s: str) -> str:
    if not s:
        return ""
    s = IMAGE_MD_RE.sub("", s)
    s = s.replace("\r", "\n")
    # drop standalone image lines
    lines = []
    for line in s.split("\n"):
        if IMAGE_MD_RE.search(line):
            continue
        lines.append(line)
    s = "\n".join(lines)
    s = URL_RE.sub("", s)
    s = EMOJI_RE.sub("", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def normalize_ingredient(raw: str) -> str:
    """
    Very aggressive ingredient normalization for 'core ingredient' extraction.
    Removes numbers, chinese numbers, units, brackets, punctuation.
    """
    if not raw:
        return ""
    s = raw.strip()
    s = clean_text(s)
    s = re.sub(r"[\d\.\-\+\*/×xX]+", " ", s)
    s = "".join(ch for ch in s if ch not in CHN_NUM)
    # remove units/measure words (substring)
    for w in sorted(MEASURE_WORDS, key=len, reverse=True):
        s = s.replace(w, " ")
    s = re.sub(r"[（）()\[\]【】{}<>“”\"'’`~!@#$%^&*_+=|\\:;,.，。！？?、/]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # keep only first chunk if multiple words
    if " " in s:
        # often "土豆 去皮" -> take first token "土豆"
        s = s.split(" ")[0].strip()
    return s


def extract_core_ingredients(ings: List[str], topn: int = 3) -> List[str]:
    cand = []
    for x in ings or []:
        y = normalize_ingredient(x)
        if not y:
            continue
        if y in CONDIMENT_STOP:
            continue
        # too short / generic
        if len(y) <= 1:
            continue
        cand.append(y)
    # de-dup preserve order
    seen = set()
    out = []
    for y in cand:
        if y not in seen:
            seen.add(y)
            out.append(y)
    return out[:topn]


def detect_method(rec: Dict[str, Any]) -> str:
    text = " ".join((rec.get("recipeInstructions") or []) + (rec.get("keywords") or []))
    text = clean_text(text)
    for name, kws in COOK_METHOD_HINTS:
        for k in kws:
            if k in text:
                return name
    return "其他"


def is_clean_enough(rec: Dict[str, Any]) -> bool:
    """更严格的脏数据过滤（用于“代表 recipe”挑选）"""
    name = clean_text(rec.get("name", ""))
    dish = clean_text(rec.get("dish", ""))
    desc = clean_text(rec.get("description", ""))

    # 1) 标题/描述：明显广告、引流、链接
    for w in PROMO_BAD_WORDS:
        if w and (w in name or w in dish or w in desc):
            return False
    if re.search(r"(https?://|www\.|\.(com|cn|net|org)\b)", name + " " + desc, flags=re.I):
        return False

    # 2) 食材：过短/明显乱码/含引流
    ings = rec.get("recipeIngredient") or []
    if not isinstance(ings, list) or len(ings) < 3:
        return False
    bad_ing_hits = 0
    for it in ings[:50]:
        it = clean_text(str(it))
        if not it:
            bad_ing_hits += 1
            continue
        if re.search(r"(https?://|www\.|扫码|加群|公众号|微信|私信|VX|vx|淘宝|京东|旗舰店)", it, flags=re.I):
            return False
        # 非中英文数字比例过高（大量符号/乱码）
        alnum = len(re.findall(r"[0-9A-Za-z\u4e00-\u9fff]", it))
        if len(it) >= 6 and alnum / max(len(it), 1) < 0.55:
            bad_ing_hits += 1
    if bad_ing_hits >= 3:
        return False

    # 3) 步骤：必须是 list 且至少 4 步；过滤“成品图/点赞关注”类
    steps = rec.get("recipeInstructions") or []
    if not isinstance(steps, list) or len(steps) < 4:
        return False
    bad_step = 0
    for s in steps[:60]:
        s = clean_text(str(s))
        if not s:
            bad_step += 1
            continue
        if re.search(r"(成品图|如图|开动|拍照|点赞|关注|收藏|转发|下次再来|老板|广告|链接|淘宝|京东|公众号|微信)", s):
            bad_step += 1
    # 允许少量“拍照/开动”出现，但太多说明不严谨
    if bad_step / max(len(steps), 1) > 0.35:
        return False

    return True

# ========== 代表菜谱筛选：质量评分（越高越优先） ==========

ACTION_VERBS = [
    "切","剁","拍","洗","焯","焯水","泡","浸泡","腌","腌制","拌","搅拌",
    "炒","煎","炸","烤","蒸","煮","炖","焖","烧","卤","煲","汆","煨",
    "下锅","倒入","加入","放入","翻炒","煮开","烧开","收汁","调味","装盘","出锅",
]

BAD_STEP_PHRASES = [
    "拍照","开动","如图","成品图","效果图","喜欢点赞","记得关注","欢迎关注","加群","公众号","微信","私信",
    "链接","淘宝","京东","旗舰店","客服","广告",
]

BAD_KEYWORD_PATTERNS = [
    r"^\s*$",
    r"(http|www\.|\.com\b|\.cn\b)",
    r"(点击|扫码|关注|加群|公众号|微信|私信|VX|vx|淘宝|京东|旗舰店)",
]

def _step_quality_score(steps: List[str]) -> float:
    """0~1：偏好 6~12 步，且大多数步骤像“动作指令”"""
    if not steps:
        return 0.0
    n = len(steps)

    # 步数拟合：6~12最佳，过少/过多扣分
    if 6 <= n <= 12:
        step_fit = 1.0
    elif 4 <= n <= 15:
        step_fit = 0.7
    else:
        step_fit = 0.3

    action_hits = 0
    bad_hits = 0
    nonempty = 0
    for s in steps[:60]:
        s = clean_text(str(s))
        if not s:
            continue
        nonempty += 1
        if any(p in s for p in BAD_STEP_PHRASES):
            bad_hits += 1
        if any(v in s for v in ACTION_VERBS):
            action_hits += 1
        if len(s) <= 3:
            bad_hits += 1

    if nonempty == 0:
        return 0.0
    action_ratio = action_hits / nonempty
    bad_ratio = bad_hits / nonempty

    score = 0.55 * step_fit + 0.55 * action_ratio - 0.6 * bad_ratio
    return max(0.0, min(1.0, score))

def _ingredient_quality_score(ings: List[str]) -> float:
    """0~1：偏好 5~16 个食材，且噪声/广告少"""
    if not ings:
        return 0.0
    n = len(ings)
    if 5 <= n <= 16:
        len_fit = 1.0
    elif 3 <= n <= 25:
        len_fit = 0.75
    else:
        len_fit = 0.4

    bad = 0
    for it in ings[:60]:
        it = clean_text(str(it))
        if not it:
            bad += 1
            continue
        if re.search(r"(https?://|www\.|扫码|加群|公众号|微信|私信|VX|vx|淘宝|京东|旗舰店|客服)", it, flags=re.I):
            bad += 1
            continue
        alnum = len(re.findall(r"[0-9A-Za-z\u4e00-\u9fff]", it))
        if len(it) >= 6 and alnum / max(len(it), 1) < 0.55:
            bad += 1
    bad_ratio = bad / max(min(len(ings), 60), 1)

    score = 0.7 * len_fit + 0.6 * (1.0 - bad_ratio)
    return max(0.0, min(1.0, score))

def _keyword_quality_score(keywords: List[str], dish: str, name: str) -> float:
    """0~1：偏好“xx怎么做/xx的做法/家常做法”等高信息关键词，且无广告/乱码"""
    if not keywords:
        return 0.0
    dish = clean_text(dish)
    name = clean_text(name)

    good = 0.0
    bad = 0.0
    seen = set()
    for kw in keywords[:30]:
        kw = clean_text(str(kw))
        if not kw or kw in seen:
            continue
        seen.add(kw)

        if any(re.search(p, kw, flags=re.I) for p in BAD_KEYWORD_PATTERNS):
            bad += 1
            continue

        is_question = ("怎么做" in kw) or ("做法" in kw)
        has_dish = (dish and dish in kw) or (name and name in kw)
        is_category = len(kw) <= 6 and re.fullmatch(r"[\u4e00-\u9fff]+", kw) is not None

        if is_question and has_dish:
            good += 2
        elif is_question:
            good += 1
        elif has_dish and len(kw) <= 20:
            good += 1.2
        elif is_category:
            good += 0.5
        else:
            if len(kw) > 30:
                bad += 1

    denom = max(len(seen), 1)
    good_ratio = min(good / denom, 2.0) / 2.0
    bad_ratio = min(bad / denom, 1.0)

    score = 0.75 * good_ratio + 0.35 * (1.0 - bad_ratio)
    return max(0.0, min(1.0, score))

def _filter_good_keywords(keywords: List[str], dish: str, name: str, k: int = 6) -> List[str]:
    """给 query view 用：保留更像“检索 query”的关键词"""
    if not keywords:
        return []
    dish = clean_text(dish)
    name = clean_text(name)

    kept = []
    seen = set()
    for kw in keywords:
        kw = clean_text(str(kw))
        if not kw or kw in seen:
            continue
        seen.add(kw)
        if any(re.search(p, kw, flags=re.I) for p in BAD_KEYWORD_PATTERNS):
            continue
        if len(kw) > 35:
            continue
        if (dish and dish in kw) or (name and name in kw) or ("怎么做" in kw) or ("做法" in kw):
            kept.append(kw)
        else:
            if len(kw) <= 6 and re.fullmatch(r"[\u4e00-\u9fff]+", kw):
                kept.append(kw)
        if len(kept) >= k:
            break
    return kept

def score_recipe(rec: Dict[str, Any]) -> float:
    """
    Heuristic score for representative selection.
    """
    ings = rec.get("recipeIngredient") or []
    steps = rec.get("recipeInstructions") or []
    name = clean_text(rec.get("name") or "")
    dish = clean_text(rec.get("dish") or "")

    if not name:
        return -999.0
    if not ings or not steps:
        return -50.0
    if not is_clean_enough(rec):
        return -10.0
    if dish.lower() == "unknown" or dish == "":
        # allow but downweight
        base = 0.3
    else:
        base = 1.0

    ing_n = len(ings)
    step_n = len(steps)

    # prefer moderate lengths
    ing_bonus = 1.0 - abs(ing_n - 10) / 20.0   # peak near 10
    step_bonus = 1.0 - abs(step_n - 8) / 16.0  # peak near 8
    ing_bonus = max(0.0, ing_bonus)
    step_bonus = max(0.0, step_bonus)

    # penalize suspiciously short / long
    penalty = 0.0
    if step_n < 3:
        penalty += 0.8
    if step_n > 25:
        penalty += 0.3
    if ing_n < 3:
        penalty += 0.5
    if ing_n > 30:
        penalty += 0.2

    # promo/url/emoji already cleaned; penalize if still has url patterns
    desc = rec.get("description") or ""
    if URL_RE.search(desc):
        penalty += 0.6

    return base + 1.2 * ing_bonus + 1.2 * step_bonus - penalty


# ----------------------------
# Online top-K per dish
# ----------------------------

def recipe_signature(rec: Dict[str, Any]) -> str:
    """Compute a stable-ish signature for de-duplicating near-identical recipes.

    Rationale: in the raw dump, the same dish can appear multiple times with
    almost identical ingredients/steps. When selecting representative recipes,
    we want to avoid redundant candidates crowding out diversity.

    We intentionally keep it simple and cheap:
      - dish/name
      - normalized ingredient SET
      - first few cleaned steps
    """
    dish = (rec.get("dish") or rec.get("name") or "").strip()

    raw_ings = rec.get("recipeIngredient") or rec.get("ingredients") or []
    ings = [normalize_ingredient(x) for x in raw_ings if isinstance(x, str)]
    ings = sorted(set([x for x in ings if x]))

    raw_steps = rec.get("recipeInstructions") or rec.get("steps") or []
    steps = [clean_text(x) for x in raw_steps if isinstance(x, str)]
    steps = [re.sub(r"\s+", " ", s).strip() for s in steps if s.strip()]
    steps_short = "|".join(steps[:3])

    base = f"{dish}||{','.join(ings)}||{steps_short}"
    return hashlib.md5(base.encode("utf-8")).hexdigest()



@dataclass
class SelectedItem:
    score: float
    method: str
    sig: str
    rec: Dict[str, Any]


class DishSelector:
    def __init__(self, k: int, seed: int = 42):
        self.k = k
        self.rng = random.Random(seed)
        self.items: Dict[str, List[SelectedItem]] = {}
        self.seen_sig: Dict[str, set] = {}

    def offer(self, dish: str, rec: Dict[str, Any]) -> None:
        dish = dish.strip() if dish else "Unknown"
        sig = recipe_signature(rec)

        if dish not in self.items:
            self.items[dish] = []
            self.seen_sig[dish] = set()

        # de-dup within dish
        if sig in self.seen_sig[dish]:
            return

        sc = score_recipe(rec)
        if sc < 0:
            return

        method = detect_method(rec)

        cur = self.items[dish]
        # diversity bonus: if method not present, treat slightly higher
        existing_methods = {it.method for it in cur}
        if method not in existing_methods:
            sc += 0.15

        candidate = SelectedItem(score=sc, method=method, sig=sig, rec=rec)

        if len(cur) < self.k:
            cur.append(candidate)
            self.seen_sig[dish].add(sig)
            return

        # replace worst if better
        worst_i = min(range(len(cur)), key=lambda i: cur[i].score)
        if candidate.score > cur[worst_i].score:
            # remove worst
            self.seen_sig[dish].discard(cur[worst_i].sig)
            cur[worst_i] = candidate
            self.seen_sig[dish].add(sig)

    def iter_selected(self) -> Iterable[Tuple[str, SelectedItem]]:
        for dish, lst in self.items.items():
            # stable order: best first
            lst_sorted = sorted(lst, key=lambda x: x.score, reverse=True)
            for it in lst_sorted:
                yield dish, it


# ----------------------------
# Reading input (json array / jsonl)
# ----------------------------

def iter_recipes(path: Path):
    """
    Auto-detect:
    - JSON array: file starts with '['  -> stream via ijson
    - JSONL: otherwise -> parse per line as dict
    """
    # peek first non-whitespace char
    with path.open("rb") as f:
        head = f.read(4096)
    # remove BOM / whitespace
    head_str = head.decode("utf-8", errors="ignore").lstrip()
    if not head_str:
        return

    if head_str[0] == "[":
        # JSON array
        if ijson is None:
            raise RuntimeError(
                "Detected JSON array. Please `pip install ijson` or convert to jsonl."
            )
        with path.open("rb") as f:
            for obj in ijson.items(f, "item"):
                if isinstance(obj, dict):
                    yield obj
    else:
        # JSONL (one dict per line)
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj



# ----------------------------
# View generators
# ----------------------------

def build_recipe_text(rec: Dict[str, Any]) -> str:
    """
    Full context text for RAG (truth store). Keep it clean and structured.
    """
    name = clean_text(rec.get("name") or "")
    dish = clean_text(rec.get("dish") or "")
    desc = clean_text(rec.get("description") or "")
    ings = [clean_text(x) for x in (rec.get("recipeIngredient") or []) if clean_text(x)]
    steps = [clean_text(x) for x in (rec.get("recipeInstructions") or []) if clean_text(x)]
    kws = [clean_text(x) for x in (rec.get("keywords") or []) if clean_text(x)]

    lines = []
    lines.append(f"菜名：{name}")
    if dish and dish.lower() != "unknown":
        lines.append(f"标准菜名：{dish}")
    if kws:
        lines.append("标签：" + "、".join(kws[:12]))
    if desc:
        lines.append("简介：" + desc)
    if ings:
        lines.append("用料：" + "；".join(ings))
    if steps:
        lines.append("步骤：")
        for i, s in enumerate(steps, 1):
            lines.append(f"{i}. {s}")
    return "\n".join(lines).strip()


def build_summary(rec: Dict[str, Any]) -> str:
    name = clean_text(rec.get("name") or "")
    dish = clean_text(rec.get("dish") or "")
    ings = rec.get("recipeIngredient") or []
    steps = rec.get("recipeInstructions") or []
    kws = rec.get("keywords") or []

    core = extract_core_ingredients(ings, topn=4)
    method = detect_method(rec)
    tag_hint = "、".join([clean_text(x) for x in kws[:6] if clean_text(x)])

    step_hint = " / ".join([clean_text(x) for x in steps[:2] if clean_text(x)])
    head = dish if dish and dish.lower() != "unknown" else name
    return clean_text(
        f"{head}（{method}）| 核心食材：{'、'.join(core) if core else '—'}"
        f"{' | 标签：' + tag_hint if tag_hint else ''}"
        f"{' | 关键步骤：' + step_hint if step_hint else ''}"
    )


def gen_query_views(rec: Dict[str, Any]) -> List[Tuple[str, str]]:
    """
    Return list of (view_type, query_string)
    """
    name = clean_text(rec.get("name") or "")
    dish = clean_text(rec.get("dish") or "")
    kws = [clean_text(x) for x in (rec.get("keywords") or []) if clean_text(x)]

    target = dish if dish and dish.lower() != "unknown" else name
    ings = rec.get("recipeIngredient") or []
    core = extract_core_ingredients(ings, topn=3)

    views: List[Tuple[str, str]] = []

    # how-to / dish intent
    views += [
        ("how_to", f"{target}怎么做"),
        ("how_to", f"{target}的做法"),
        ("how_to", f"{target}家常做法"),
    ]

    # ingredient-driven
    if len(core) >= 2:
        views += [
            ("ingredient", f"{core[0]} {core[1]} 做什么菜"),
            ("ingredient", f"只有{core[0]}和{core[1]}能做什么"),
        ]
    elif len(core) == 1:
        views += [
            ("ingredient", f"{core[0]}能做什么家常菜"),
        ]

    # health-ish (generic)
    views += [
        ("health", f"少油少盐{target}怎么做"),
        ("health", f"减脂版{target}怎么做"),
    ]

    # planning / dinner intent (light)
    views += [
        ("plan", f"晚餐做{target}怎么搭配"),
        ("plan", f"{target}配什么菜好"),
    ]

    # reuse 1-2 provided keywords if they look like queries
    # (many XCF keywords are already "xxx的做法")
    for q in kws[:3]:
        if len(q) >= 4 and ("做法" in q or "怎么做" in q):
            views.append(("keyword", q))

    # dedup + trim
    seen = set()
    out = []
    for vt, q in views:
        q = clean_text(q)
        if not q or len(q) < 3:
            continue
        if q not in seen:
            seen.add(q)
            out.append((vt, q))
    return out[:12]  # cap per recipe


# ----------------------------
# Main pipeline
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default=r"E:\Agentic recipe\data\recipe_corpus_full.json", help="recipe corpus file (.json or .jsonl)")
    ap.add_argument("--out_dir", type=str, default="rag_out", help="output directory")
    ap.add_argument("--k_per_dish", type=int, default=4, help="representative recipes per dish")
    ap.add_argument("--max_recipes", type=int, default=0, help="for quick debug; 0 = no limit")
    ap.add_argument("--skip_unknown_dish", action="store_true", help="drop dish=='Unknown'")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selector = DishSelector(k=args.k_per_dish, seed=args.seed)

    # 1) stream + online select topK per dish
    n_in = 0
    for rec in iter_recipes(in_path):
        n_in += 1
        if args.max_recipes and n_in > args.max_recipes:
            break

        # basic field hygiene
        rec["name"] = clean_text(rec.get("name") or "")
        rec["dish"] = clean_text(rec.get("dish") or "Unknown")
        rec["description"] = clean_text(rec.get("description") or "")
        rec["recipeIngredient"] = [clean_text(x) for x in (rec.get("recipeIngredient") or []) if clean_text(x)]
        rec["recipeInstructions"] = [clean_text(x) for x in (rec.get("recipeInstructions") or []) if clean_text(x)]
        rec["keywords"] = [clean_text(x) for x in (rec.get("keywords") or []) if clean_text(x)]

        dish = rec.get("dish") or "Unknown"
        if args.skip_unknown_dish and (dish.lower() == "unknown" or dish == ""):
            continue

        selector.offer(dish, rec)

        if n_in % 200000 == 0:
            print(f"… processed {n_in:,} recipes")

    print(f"✅ scanned recipes: {n_in:,}")
    print(f"✅ dishes selected: {len(selector.items):,}")

    # 2) write outputs
    store_path = out_dir / "recipes_store.jsonl"
    qv_path = out_dir / "query_views.jsonl"
    sum_path = out_dir / "recipe_summaries.jsonl"

    recipe_id = 0
    qv_id = 0

    with store_path.open("w", encoding="utf-8") as f_store, \
         qv_path.open("w", encoding="utf-8") as f_qv, \
         sum_path.open("w", encoding="utf-8") as f_sum:

        for dish, it in selector.iter_selected():
            rec = it.rec

            rid = recipe_id
            recipe_id += 1

            # truth store
            store_obj = {
                "recipe_id": rid,
                "dish": dish,
                "name": rec.get("name"),
                "author": rec.get("author"),
                "keywords": rec.get("keywords", []),
                "description": rec.get("description", ""),
                "recipeIngredient": rec.get("recipeIngredient", []),
                "recipeInstructions": rec.get("recipeInstructions", []),
                "method": it.method,
                "score": round(it.score, 4),
                "rag_text": build_recipe_text(rec),
            }
            f_store.write(json.dumps(store_obj, ensure_ascii=False) + "\n")

            # summary index
            sum_obj = {
                "recipe_id": rid,
                "dish": dish,
                "summary": build_summary(rec),
            }
            f_sum.write(json.dumps(sum_obj, ensure_ascii=False) + "\n")

            # query views index
            for view_type, query in gen_query_views(rec):
                qv_obj = {
                    "qv_id": qv_id,
                    "recipe_id": rid,
                    "dish": dish,
                    "view": view_type,
                    "query": query,
                }
                qv_id += 1
                f_qv.write(json.dumps(qv_obj, ensure_ascii=False) + "\n")

    print("🎉 Done.")
    print("  -", store_path)
    print("  -", sum_path)
    print("  -", qv_path)


if __name__ == "__main__":
    main()
