from pathlib import Path

# ===== 你提供的配置 =====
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

# ===== 输入 / 输出路径，按你的目录改 =====
SRC_PATH = Path(r"E:\Agentic recipe\fridge_ingredient_vocab.txt")          # 原始带频次的词表
DST_PATH = Path(r"E:\Agentic recipe\fridge_ingredient_vocab_clean.txt")    # 输出：生成 GRPO prompt 用


def is_bad_token(tok: str) -> bool:
    """判断一个词是不是应该被丢掉（量词/单位/动词/中文数字等）"""
    # 任何包含中文数字的，直接丢
    if any(ch in tok for ch in CHN_NUM):
        return True

    # 包含量词 / 单位关键词
    if any(w in tok for w in MEASURE_WORDS):
        return True

    # 包含明显的做菜动作 / 描述词
    if any(v in tok for v in COOKING_VERBS):
        return True

    # 一些太短又太泛的词（按需，可选）
    # 这里我比较保守，只过滤特别模糊的几个
    if tok in {"料", "酱", "油", "水"}:
        return True

    return False


def main():
    assert SRC_PATH.exists(), f"{SRC_PATH} 不存在，请确认路径。"

    kept = []
    dropped = []

    with SRC_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 原文件是 “词  频次”，所以按空白切一下
            parts = line.split()
            if not parts:
                continue
            word = parts[0]   # 食材名
            # freq = int(parts[1]) if len(parts) > 1 else None

            if is_bad_token(word):
                dropped.append(word)
                continue
            kept.append(word)

    DST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DST_PATH.open("w", encoding="utf-8") as f:
        for w in kept:
            f.write(w + "\n")

    print(f"✅ 原始词条：{len(kept) + len(dropped)} 个")
    print(f"✅ 保留食材：{len(kept)} 个，已保存到 {DST_PATH}")
    print(f"🚮 丢弃含量词/单位/动词的词：{len(dropped)} 个（如需检查可打印 dropped 列表）")


if __name__ == "__main__":
    main()
