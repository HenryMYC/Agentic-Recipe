"""Small, deliberately adversarial development set, authored independently of the recipe corpus."""

from collections import Counter
import json
from agentic_recipe.knowledge.constraints import decide
from agentic_recipe.recipe_agent_v3.recipe_agent.food_filter import expand_taboos

# (restriction, evidence, desired policy state). These are regression checks, not prevalence estimates.
CASES = [
    ("猪肉", "猪里脊", "REJECT"),
    ("猪肉", "五花肉", "REJECT"),
    ("猪肉", "猪油", "REJECT"),
    ("牛肉", "牛柳", "REJECT"),
    ("乳制品", "全脂奶粉", "REJECT"),
    ("乳制品", "芝士", "REJECT"),
    ("海鲜", "生蚝", "REJECT"),
    ("海鲜", "虾仁", "REJECT"),
    ("鸡蛋", "蛋液", "REJECT"),
    ("番茄", "西红柿", "REJECT"),
    ("土豆", "洋芋", "REJECT"),
    ("辣", "小米辣", "REJECT"),
    ("肉类", "牛腩", "REJECT"),
    ("肉类", "鸡翅中", "REJECT"),
    ("花生", "花生油", "REJECT"),
    ("猪肉", "牛里脊", "ALLOW"),
    ("猪肉", "牛肉末", "ALLOW"),
    ("猪肉", "羊排骨", "ALLOW"),
    ("葱", "洋葱末", "ALLOW"),
    ("牛肉", "牛油果", "ALLOW"),
    ("乳制品", "椰奶", "ALLOW"),
    ("海鲜", "小米", "ALLOW"),
    ("花生", "生菜", "ALLOW"),
    ("鸡肉", "鸡蛋", "ALLOW"),
    ("猪肉", "里脊", "UNKNOWN"),
    ("牛肉", "肉末", "UNKNOWN"),
    ("猪肉", "排骨", "UNKNOWN"),
    ("花生", "无花生", "UNKNOWN"),
    ("鱼", "鱼香", "UNKNOWN"),
    ("花生", "复合酱料", "UNKNOWN"),
    ("鸡蛋", "蛋白", "UNKNOWN"),
    ("乳制品", "植脂末", "UNKNOWN"),
    ("海鲜", "蚝油", "UNKNOWN"),
]


def compare():
    counts = Counter()
    for restriction, text, expected in CASES:
        old = any(term in text for term in expand_taboos([restriction], include_categories=False))
        result = decide(dict(ingredients=[text]), [restriction])
        counts[expected] += 1
        counts["old_missed"] += int(not old and expected != "ALLOW")
        counts["old_overblocked"] += int(old and expected == "ALLOW")
        counts["new_missed"] += int(result.status == "ALLOW" and expected != "ALLOW")
        counts["new_overblocked"] += int(result.status != "ALLOW" and expected == "ALLOW")
        counts["new_status_errors"] += int(result.status != expected)
    return dict(counts)


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
