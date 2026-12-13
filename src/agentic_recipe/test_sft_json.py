"""Inspect an SFT dataset explicitly via python -m agentic_recipe.test_sft_json PATH."""

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="预览前五条 SFT 样本并统计菜名")
    parser.add_argument("path", type=Path, help="SFT JSONL 数据文件")
    args = parser.parse_args()
    counts = Counter()
    with args.path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            record = json.loads(line)
            if index < 5:
                print(index, record)
            metadata = record.get("meta") or {}
            dish = record.get("dish") or metadata.get("dish_name") or metadata.get("dish")
            if dish:
                counts[dish] += 1
    print(counts.most_common(20))


if __name__ == "__main__":
    main()
