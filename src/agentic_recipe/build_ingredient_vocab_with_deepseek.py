# src/tools/build_ingredient_vocab_with_deepseek.py

import json
import os
import time
from pathlib import Path
from typing import List, Dict

import requests  # 你需要 pip install requests

# ========== 配置区域 ==========

# 你的 DeepSeek API Key —— 自己填
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")

# DeepSeek API 的基础 URL（按官方文档来，如果变了你自己改）
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"

# 输入候选词列表：每行一个候选字符串
RAW_CANDIDATES_PATH = Path(r"E:\Agentic recipe\raw_ingredient_candidates.txt")

# 输出：最终的“食材词表”
OUTPUT_VOCAB_PATH = Path(r"E:\Agentic recipe\ingredient_vocab.txt")

# 中间缓存：标注结果 JSON（方便断点续跑）
CACHE_JSON_PATH = Path(r"E:\Agentic recipe\ingredient_vocab_labeled.json")

# 每次请求处理多少个候选
BATCH_SIZE = 5000

# 每次请求之间的最小间隔，避免 QPS 过高
REQUEST_INTERVAL = 1  # 单位：秒


# ========== 调用 DeepSeek 模型 ==========

def call_deepseek(messages: List[Dict[str, str]]) -> str:
    """
    调用 DeepSeek Chat API，返回 assistant 的 content 文本。
    这里用的是最通用的 chat.completions 接口。
    """
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("Please set the DEEPSEEK_API_KEY environment variable.")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
    }

    payload = {
        "model": "deepseek-chat",   # 或者 deepseek-coder 等，你按自己账号支持的来
        "messages": messages,
        "temperature": 0.2,
    }

    resp = requests.post(DEEPSEEK_API_URL, headers=headers, data=json.dumps(payload))
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


# ========== 构造 prompt & 解析结果 ==========

SYSTEM_PROMPT = """你是一个中文食材名称清洗与规范化助手。
现在会给你一批候选“词语”，这些词多数来自菜谱的原始用料字段，可能包含噪音。
你的任务是对于每个候选词，判断：
1. 它是否是一个“具体的食材名”或“食材类别”（例如：鸡胸肉、西兰花、胡萝卜、虾仁、牛肉）；
2. 如果是，请给出一个“规范化后的食材名”（尽量用常见、简短的中文名）；
3. 如果不是食材名（例如：适量、少许、切成小段、加入调料），则返回空字符串。

请严格按照下面的 JSON 格式返回一个列表（不要多输出解释）：
[
  {"raw": "原始词语1", "normalized": "规范化食材名或空字符串"},
  {"raw": "原始词语2", "normalized": "规范化食材名或空字符串"},
  ...
]
"""


def build_user_prompt_for_batch(candidates: List[str]) -> str:
    """
    构造给 DeepSeek 的 user prompt，把一批候选词放进去。
    """
    lines = "\n".join(f"- {w}" for w in candidates)
    return f"""下面是这一批候选词，请你按要求处理：

{lines}

请只返回 JSON 列表，不要加任何其他文字。"""


def parse_deepseek_output_to_dicts(output: str) -> List[Dict[str, str]]:
    """
    将 DeepSeek 返回的 JSON 文本解析为 Python 列表。
    """
    # 有时模型会在前后加奇怪字符，简单做个截取
    # 尝试找到第一个 '[' 和最后一个 ']' 之间的内容
    start = output.find("[")
    end = output.rfind("]")
    if start >= 0 and end > start:
        output = output[start:end + 1]

    try:
        data = json.loads(output)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        print("⚠️ 无法解析 DeepSeek 输出为 JSON，原始输出：")
        print(output)
        return []
    return []


# ========== 主流程 ==========

def load_raw_candidates() -> List[str]:
    """
    从 RAW_CANDIDATES_PATH 读入候选词，每行一个，去重。
    """
    assert RAW_CANDIDATES_PATH.exists(), f"{RAW_CANDIDATES_PATH} 不存在，请先生成候选词文件。"
    items = set()
    with RAW_CANDIDATES_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w:
                items.add(w)
    candidates = sorted(items)
    print(f"📥 读取原始候选词 {len(candidates)} 个")
    return candidates


def save_cache(cache: Dict[str, str]):
    CACHE_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def load_cache() -> Dict[str, str]:
    if not CACHE_JSON_PATH.exists():
        return {}
    with CACHE_JSON_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"📂 载入已有标注缓存 {len(data)} 条")
    return data


def main():
    candidates = load_raw_candidates()
    cache = load_cache()  # { raw: normalized or "" }

    # 过滤掉已经标注过的
    pending = [w for w in candidates if w not in cache]
    print(f"⏳ 需要发送到 DeepSeek 标注的剩余候选词：{len(pending)} 个")

    for i in range(0, len(pending), BATCH_SIZE):
        batch = pending[i:i + BATCH_SIZE]
        print(f"🛰️ 处理第 {i} ~ {i + len(batch) - 1} 个候选词...")

        user_prompt = build_user_prompt_for_batch(batch)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        try:
            output = call_deepseek(messages)
        except Exception as e:
            print("❌ 调用 DeepSeek 失败：", e)
            print("⚠️ 建议稍后重试，缓存不会丢失。")
            break

        records = parse_deepseek_output_to_dicts(output)
        # 将结果写入 cache
        for rec in records:
            raw = rec.get("raw", "").strip()
            normalized = rec.get("normalized", "").strip()
            if raw:
                cache[raw] = normalized

        save_cache(cache)

        # 稍微睡一会，避免 QPS 过高
        time.sleep(REQUEST_INTERVAL)

    # 生成最终的 vocab（去掉空字符串 + 去重）
    vocab = set()
    for raw, norm in cache.items():
        if norm:
            vocab.add(norm)

    vocab = sorted(vocab)
    OUTPUT_VOCAB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_VOCAB_PATH.open("w", encoding="utf-8") as f:
        for w in vocab:
            f.write(w + "\n")

    print(f"✅ 标注完成，最终食材词表 {len(vocab)} 个，已保存至 {OUTPUT_VOCAB_PATH}")


if __name__ == "__main__":
    main()
