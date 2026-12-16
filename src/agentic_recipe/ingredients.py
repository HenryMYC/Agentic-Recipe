"""Shared normalization for search and inventory only. Never discard original evidence."""

import re
import unicodedata

ALIASES = {
    "西红柿": "番茄",
    "洋芋": "土豆",
    "马铃薯": "土豆",
    "西蓝花": "西兰花",
    "大蒜": "蒜",
    "鸡胸脯肉": "鸡胸肉",
    "番茄炒鸡蛋": "番茄炒蛋",
}
QUANTITY = re.compile(
    r"^(?:(?:约|适量|少许|若干|少量|一些|一点)|"
    r"(?:[0-9.½/⁄半一二两三四五六七八九十]+\s*(?:千克|毫升|公斤|大勺|小勺|克|斤|个|枚|颗|根|块|只|条|片|勺|杯|把|瓣|碗|粒|张|段|kg|ml|g|l))|[0-9.½/⁄]+)\s*",
    re.I,
)


def normalized(s):
    s = unicodedata.normalize("NFKC", s).lower().strip()
    for a, b in ALIASES.items():
        s = s.replace(a, b)
    return s


def ingredient(s):
    # A qualification may precede the food. Bare Chinese numerals can be
    # part of its name (三文鱼, 五花肉), so require a unit for them.
    text = normalized(s)
    plain = re.sub(r"\([^()]*\)", " ", text).strip()
    return QUANTITY.sub("", plain).strip() or text
