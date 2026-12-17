"""Resolve overlapping food names first. Never use embedding similarity to grant exceptions."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import re
import unicodedata

from ..ingredients import ALIASES

# Direct parent links. Ambiguous sources and possible ingredients are not IS_A.
GROUPS = {
    "坚果": "核桃 杏仁 腰果 榛子 开心果 板栗 松子 巴旦木",
    "核桃": "核桃仁 核桃粉",
    "杏仁": "杏仁粉 杏仁片",
    "酒": "料酒 黄酒 白酒 米酒 朗姆酒 红酒 啤酒 葡萄酒",
    "小麦": "面粉",
    "淀粉": "木薯粉 玉米淀粉 水淀粉 土豆淀粉 生粉",
    "大豆": "豆腐 豆浆 黄豆 腐竹",
    "糖": "白糖 红糖 冰糖 细砂糖",
    "肉类": "猪肉 牛肉 羊肉 鸡肉 鸭肉",
    "猪肉": "猪五花肉 猪里脊 猪梅花肉 猪排 猪蹄 猪肝 猪腰 猪肚 猪血 猪肉末 猪肉馅 猪油 猪排骨 猪肉丝",
    "牛肉": "牛腩 牛里脊 肥牛 牛排 牛腱 牛筋 牛肉末 牛肉馅 牛排骨 牛肉丝",
    "羊肉": "羊排 羊腿 羊蝎子 羊腩 羊里脊 羊肉末 羊肉馅",
    "鸡肉": "鸡爪 鸡腿 鸡胸肉 鸡翅 鸡里脊 鸡肉末 鸡肉馅",
    "海鲜": "虾 蟹 鱼 贝 鱿鱼 章鱼 海参",
    "虾": "虾仁 虾皮 虾米",
    "鱼": "草鱼 青鱼 鲤鱼 鳊鱼 鲳鱼 黑鱼 鲫鱼 鳜鱼 大头鱼 带鱼 黄花鱼 三文鱼 金枪鱼 鳕鱼 鲈鱼 鱼籽",
    "贝": "蛤蜊 扇贝 生蚝 鲍鱼",
    "乳制品": "牛奶 羊奶 奶粉 奶油 黄油 奶酪 酸奶 炼乳 乳清粉 乳糖",
    "奶粉": "全脂奶粉 脱脂奶粉",
    "鸡蛋": "蛋清 蛋黄 蛋液",
    "花生": "花生酱 花生油",
    "葱": "大葱 小葱 葱花 香葱 葱末",
    "蒜": "蒜蓉 蒜末 蒜瓣 蒜头",
    "辣": "尖椒 泡椒 辣椒 小米椒 朝天椒 剁椒 郫县豆瓣 豆瓣酱 辣酱 麻辣 火锅底料",
    "洋葱": "洋葱末 洋葱丝 洋葱粉",
    "芝麻": "黑芝麻 白芝麻",
    "醋": "香醋 白醋 米醋 陈醋",
    "面粉": "全麦粉 低筋面粉 高筋面粉 中筋面粉",
}
SYNONYMS = {
    **{k: v for k, v in ALIASES.items() if k != "番茄炒鸡蛋"},
    "鸡": "鸡肉",
    "鸭": "鸭肉",
    "全蛋": "鸡蛋",
    "低粉": "低筋面粉",
    "低筋粉": "低筋面粉",
    "高粉": "高筋面粉",
    "高筋粉": "高筋面粉",
    "中粉": "中筋面粉",
    "中筋粉": "中筋面粉",
    "凤爪": "鸡爪",
    "芫荽": "香菜",
    "花生米": "花生",
    "猪里脊肉": "猪里脊",
    "牛里脊肉": "牛里脊",
    "羊里脊肉": "羊里脊",
    "鸡里脊肉": "鸡里脊",
    "鸡腿肉": "鸡腿",
    "鱼肉": "鱼",
    "虾肉": "虾",
    "蟹肉": "蟹",
    "鸭腿": "鸭肉",
    "鸡中翼": "鸡翅",
    "鸡翼": "鸡翅",
    "青瓜": "黄瓜",
    "蕃茄": "番茄",
    "鸡中翅": "鸡翅",
    "鸡胸": "鸡胸肉",
    "芝士": "奶酪",
    "乳酪": "奶酪",
    "青葱": "小葱",
    "猪": "猪肉",
    "猪肉类": "猪肉",
    "牛": "牛肉",
    "牛肉类": "牛肉",
    "羊": "羊肉",
    "羊肉类": "羊肉",
    "五花肉": "猪五花肉",
    "猪脊肉": "猪里脊",
    "牛柳": "牛里脊",
    "蒜泥": "蒜蓉",
    "大米饭": "米饭",
    "独子蒜": "蒜",
    "小米辣": "小米椒",
    "鲜奶": "牛奶",
    "生姜": "姜",
    "姜末": "姜",
    "姜片": "姜",
    "姜丝": "姜",
    "食盐": "盐",
    "清水": "水",
    "白砂糖": "白糖",
}
# Add high-frequency ingredients without inventing relationships.
BASIC = set(
    """桂圆 口蘑 木瓜 十三香 孜然粉 粉丝 红豆 山药 青菜 草莓 冬瓜 小苏打 苹果 萝卜 葡萄干 杏鲍菇 白胡椒
豆豉 莲子 粘米粉 酸菜 香蕉 陈皮 红薯 百合 菠萝 抹茶粉 粉条 芒果 椰浆 孜然 豆芽 包菜
绿豆 娃娃菜 胡椒 红萝卜 草果 西葫芦 椰蓉 芋头 薏米 豌豆 蜜枣 梨 青豆 冬笋 香草精
百香果 冰块 海带 年糕 芦笋 海苔 苦瓜 西芹 莴笋 彩椒 小茴香 黑巧克力 节藕 丝瓜 银耳
洋葱 洋葱末 洋葱丝 洋葱粉 鸭蛋 鹌鹑蛋 蛋白 紫菜 胡萝卜 白萝卜 香菜 小米 玉米
番茄 土豆 西兰花 黄瓜 生抽 老抽 酱油 蚝油 盐 糖 白糖 红糖 冰糖 细砂糖 水 淀粉
玉米淀粉 水淀粉 料酒 油 食用油 玉米油 芝麻油 香油 植物油 色拉油 橄榄油 花椒油 辣椒油
鸡精 味精 花椒 八角 胡椒粉 白胡椒粉 黑胡椒 干辣椒 辣椒粉 醋 白醋 陈醋 香醋 桂皮 香叶
菜籽油 姜 豆腐 豆角 生菜 茄子 青椒 甜椒 红椒 香菇 木耳 菠菜 白菜 芹菜 芝麻 白芝麻
黑芝麻 韭菜 紫薯 酵母 糯米粉 红枣 蜂蜜 南瓜 柠檬 金针菇 枸杞 米饭 大米 面条 糯米
麻油 猪排骨 鸡翅中 奶粉 可乐 可可粉 泡打粉 五香粉 大料 蘑菇 鸡翅根 鱼香 牛油果
椰奶 可可脂 鸡蛋清 鸡蛋黄 鸡蛋蛋白 鸡蛋液 大米饭 黄豆 蚕豆 豆浆""".split()
)
# A policy may block a broad possible source without claiming a confirmed presence.
POSSIBLE = {
    "味极鲜": "大豆 小麦",
    "馅料": "*",
    "鸡粉": "鸡肉",
    "高汤": "肉类 海鲜",
    "吉利丁片": "肉类 鱼",
    "沙拉酱": "鸡蛋 乳制品",
    "面包糠": "小麦",
    "饺子皮": "小麦",
    "甜面酱": "小麦 大豆",
    "老干妈": "辣 花生 大豆",
    "黑巧克力": "乳制品",
    "皮蛋": "鸭蛋 鸡蛋",
    "十三香": "*",
    "里脊": "猪肉 牛肉 羊肉 鸡肉",
    "肉末": "猪肉 牛肉 羊肉 鸡肉",
    "肉馅": "猪肉 牛肉 羊肉 鸡肉",
    "排骨": "猪肉 牛肉 羊肉",
    "梅花肉": "猪肉",
    "培根": "猪肉",
    "火腿": "猪肉",
    "香肠": "猪肉",
    "腊肠": "猪肉",
    "叉烧": "猪肉",
    "肉丝": "猪肉 牛肉 羊肉 鸡肉",
    "瘦肉": "猪肉 牛肉 羊肉",
    "中翅": "鸡肉",
    "鸡精": "鸡肉",
    "蛋白": "鸡蛋",
    "鹌鹑蛋": "鸡蛋",
    "鱼香": "鱼",
    "蚝油": "海鲜",
    "肉": "肉类",
    "肉片": "肉类",
    "小排": "猪肉",
    "肉糜": "肉类",
    "肉丸": "肉类",
    "奶精": "乳制品",
    "植脂末": "乳制品",
    "复合酱料": "*",
    "调料包": "*",
    "秘制酱汁": "*",
    "复合调味料": "*",
}
SYNONYMS.update(
    {f"{species}肉{cut}": f"{species}肉" for species in "猪牛羊鸡鸭" for cut in ("片", "块", "丁", "糜")}
)
SYNONYMS.update(
    {
        "鸡蛋清": "蛋清",
        "鸡蛋黄": "蛋黄",
        "鸡蛋液": "蛋液",
        "鸡蛋蛋白": "蛋清",
        "辣椒油": "辣椒",
        "干辣椒": "辣椒",
        "辣椒粉": "辣椒",
        "鸡翅中": "鸡翅",
        "鸡翅根": "鸡翅",
    }
)
PARENTS = {item: parent for parent, children in GROUPS.items() for item in children.split()}
NAMES = BASIC | set(PARENTS) | set(GROUPS) | set(SYNONYMS.values()) | set(POSSIBLE)
# Single-letter species aliases are valid user restrictions, not arbitrary substring matches.
SPECIES = {"猪", "牛", "羊", "鸡", "鸭"}
VOCAB = NAMES | {x for x in SYNONYMS if x not in SPECIES}
PATTERN = re.compile("|".join(map(re.escape, sorted(VOCAB, key=lambda w: (-len(w), w)))))
NEGATION = re.compile(r"(?:无|不含|不放|免|不加|去掉)\s*$")
VERSION = sha256(
    json.dumps(
        [GROUPS, SYNONYMS, POSSIBLE, sorted(BASIC), NEGATION.pattern, "food-v5"], sort_keys=True
    ).encode()
).hexdigest()


def canonical(word):
    w = unicodedata.normalize("NFKC", word).lower().strip()
    return SYNONYMS.get(w, w)


def ancestors(word):
    path = [word]
    while word in PARENTS:
        word = PARENTS[word]
        if word in path:
            raise ValueError("ingredient cycle")
        path.append(word)
    return tuple(path)


CLOSURE = {word: ancestors(word) for word in NAMES}


def mentions(text):
    if text.strip() in SPECIES:
        yield text.strip(), canonical(text), False
        return
    for m in PATTERN.finditer(text):
        yield m.group(), canonical(m.group()), bool(NEGATION.search(text[: m.start()]))


@dataclass(frozen=True)
class Decision:
    status: str
    reason: str
    path: tuple[str, ...] = ()
    field: str = ""


def decide(candidate, restrictions, exceptions=None):
    """ALLOW means no match in this policy. UNKNOWN is excluded by all serving paths."""
    limits = {}
    for item in restrictions:
        if item.strip():
            key = canonical(item)
            allowed = {canonical(v) for v in (exceptions or {}).get(item, (exceptions or {}).get(key, []))}
            limits[key] = limits.get(key, allowed) & allowed
    if not limits:
        return Decision("ALLOW", "no_restriction")
    uncertain = None
    fields = [
        ("ingredients", candidate.get("ingredients") or []),
        ("steps", candidate.get("steps") or []),
        (
            "title",
            [candidate.get("name", ""), candidate.get("dish", ""), candidate.get("original_title", "")],
        ),
    ]
    for field, strings in fields:
        for raw in strings:
            text = unicodedata.normalize("NFKC", raw or "").lower()
            for match, word, negative in mentions(text):
                path = CLOSURE[word]
                for key, allowed in limits.items():
                    if allowed.intersection(path) and key in path:
                        continue
                    if key in path:
                        chain = path[: path.index(key) + 1]
                        if negative:
                            uncertain = uncertain or Decision("UNKNOWN", "negated", chain, field)
                            continue
                        return Decision("REJECT", "category" if len(chain) > 1 else "direct", chain, field)
                    # Keep narrower literal restrictions even if a compound was consumed.
                    if key in match and (key, word) not in {
                        ("葱", "洋葱"),
                        ("葱", "洋葱末"),
                        ("葱", "洋葱丝"),
                        ("葱", "洋葱粉"),
                        ("鱼", "鱼香"),
                    }:
                        if negative:
                            uncertain = uncertain or Decision("UNKNOWN", "negated", (key,), field)
                            continue
                        return Decision("REJECT", "literal", (key,), field)
                    possible = POSSIBLE.get(word, "").split()
                    if "*" in possible or any(
                        key in CLOSURE.get(parent, (parent,)) or parent in CLOSURE.get(key, (key,))
                        for parent in possible
                    ):
                        uncertain = uncertain or Decision("UNKNOWN", "possible_source", (word, key), field)
            # Retain literal fallback for user-defined terms and compounds outside the taxonomy.
            for key in limits:
                if key not in VOCAB and key in text:
                    if NEGATION.search(text[: text.index(key)]):
                        uncertain = uncertain or Decision("UNKNOWN", "negated", (key,), field)
                    else:
                        return Decision("REJECT", "literal", (key,), field)
    return uncertain or Decision("ALLOW", "no_match")
