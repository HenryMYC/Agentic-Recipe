import json
import re
from pathlib import Path
from typing import List, Dict, Any

# ======== 路径配置：按你自己的实际情况改 ========
INPUT_PATH = Path(r"E:\Agentic recipe\clean_recipes.jsonl")
OUTPUT_PATH = Path(r"E:\Agentic recipe\raw_ingredient_candidates.txt")

# 最多读多少条菜谱（避免一次把 150 万全读了，先采样一部分）
MAX_RECIPES = 200_000


def rough_split_ingredient(s: str) -> List[str]:
    """
    对原始的 recipeIngredient 做一个非常粗糙的拆分：
    - 把 '；'、'、'、逗号、斜杠 等当作分隔符
    - 不做太多清洗，只是把明显的多个食材拆成几段
    """
    s = str(s).strip()
    if not s:
        return []

    # 统一一些分隔符
    s = s.replace("；", "，").replace(";", "，").replace("/", "，").replace("|", "，")
    parts = re.split(r"[、，,]+", s)

    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # 去掉纯数字
        if re.fullmatch(r"[0-9\.]+", p):
            continue
        out.append(p)
    return out


def iter_recipes(path: Path, max_recipes: int = None):
    """
    迭代菜谱：
    - 如果是 jsonl：一行一个 json
    - 如果是 json 列表：[ {...}, {...}, ... ]
    """
    with path.open("r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)

        # json 列表
        if first_char == "[":
            data = json.load(f)
            for i, rec in enumerate(data):
                if max_recipes is not None and i >= max_recipes:
                    break
                yield rec
        else:
            # jsonl
            for i, line in enumerate(f):
                if max_recipes is not None and i >= max_recipes:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                yield rec


def build_raw_candidates():
    assert INPUT_PATH.exists(), f"{INPUT_PATH} 不存在，请检查路径。"

    candidates = set()

    for i, rec in enumerate(iter_recipes(INPUT_PATH, max_recipes=MAX_RECIPES)):
        ings = rec.get("recipeIngredient", [])
        if not isinstance(ings, list):
            continue

        for ing in ings:
            for piece in rough_split_ingredient(ing):
                candidates.add(piece)

        if (i + 1) % 10_000 == 0:
            print(f"🔍 已处理菜谱 {i + 1} 条，当前候选词 {len(candidates)} 个")

    print(f"✅ 总共收集到候选词 {len(candidates)} 个，写入 {OUTPUT_PATH}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for w in sorted(candidates):
            f.write(w + "\n")


if __name__ == "__main__":
    build_raw_candidates()
