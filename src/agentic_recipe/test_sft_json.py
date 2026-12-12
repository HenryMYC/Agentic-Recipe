import json
from collections import Counter

path = "E:\Agentic recipe\sft_recipes_25k.jsonl"

# 看前几条
with open(path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 5:
            break
        print(i, json.loads(line))

# 看 dish 分布
cnt = Counter()
with open(path, "r", encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        # 按你当时的字段名改，比如 rec["dish"] 或 rec["meta"]["dish_name"]
        dish = rec.get("dish") or rec.get("meta", {}).get("dish_name")
        if dish:
            cnt[dish] += 1

print(cnt.most_common(20))
