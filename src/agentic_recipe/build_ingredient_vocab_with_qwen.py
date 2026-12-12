# src/tools/build_ingredient_vocab_with_qwen.py

import json
import time
from pathlib import Path
from typing import List, Dict

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ========== 配置区域 ==========

# 本地 / HuggingFace 上的 Qwen3 模型
# 可以是：
#   - "Qwen/Qwen3-0.6B-Instruct"
#   - 或你自己 SFT 后模型的本地路径
MODEL_NAME_OR_PATH = r"E:\Agentic recipe\Qwen3-0.6B"

# 输入候选词列表：每行一个候选字符串
RAW_CANDIDATES_PATH = Path(r"E:\Agentic recipe\raw_ingredient_candidates.txt")

# 输出：最终的“食材词表”
OUTPUT_VOCAB_PATH = Path(r"E:\Agentic recipe\ingredient_vocab.txt")

# 中间缓存：标注结果 JSON（方便断点续跑）
CACHE_JSON_PATH = Path(r"E:\Agentic recipe\ingredient_vocab_labeled.json")

# 每次让 Qwen 处理多少个候选
BATCH_SIZE = 500  # 0.6B 模型，一次 40 个差不多了，多了 prompt 太长

# 每批之间稍微歇一下，防止你电脑风扇起飞（不是必须）
SLEEP_BETWEEN_BATCH = 0.1  # 秒


# ========== 模型加载 ==========
# ========== 模型加载 ==========

def load_model_and_tokenizer():
    print(f"🚀 加载本地 Qwen 模型：{MODEL_NAME_OR_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME_OR_PATH,
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME_OR_PATH,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    # Qwen 一般会自动处理 pad，但保险起见：
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model


# ========== Qwen 调用封装 ==========

SYSTEM_PROMPT = """你是一个中文食材名称清洗与规范化助手。
现在会给你一批候选“词语”，这些词多数来自菜谱的原始用料字段，可能包含噪音。
你的任务是对于每个候选词，判断：
1. 它是否是一个“具体的食材名”或“食材类别”（例如：鸡胸肉、西兰花、胡萝卜、虾仁、牛肉）；
2. 如果是，请给出一个“规范化后的食材名”（尽量用常见、简短的中文名，例如“土豆块”→“土豆”，“鸡胸肉片”→“鸡胸肉”）；
3. 如果不是食材名（例如：适量、少许、切成小段、加入调料），则返回空字符串。

请严格按照下面的 JSON 格式返回一个列表（不要多输出解释）：
[
  {"raw": "原始词语1", "normalized": "规范化食材名或空字符串"},
  {"raw": "原始词语2", "normalized": "规范化食材名或空字符串"},
  ...
]
"""


def build_user_prompt_for_batch(candidates: List[str]) -> str:
    lines = "\n".join(f"- {w}" for w in candidates)
    return f"""下面是这一批候选词，请你按要求处理：

{lines}

请只返回 JSON 列表，不要加任何其他文字。"""


def call_qwen(tokenizer, model, system_prompt: str, user_prompt: str) -> str:
    """
    使用 Qwen3-0.6B-Instruct 生成回答，返回纯文本。
    """
    device = model.device

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        text,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,      # 为了更稳定的 JSON，关掉采样
            temperature=0.0,
        )

    gen_ids = output[0][inputs.input_ids.shape[1]:]
    resp = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return resp.strip()


def parse_qwen_output_to_dicts(output: str) -> List[Dict[str, str]]:
    """
    将 Qwen 输出的 JSON 文本解析为 Python 列表。
    """
    # 有时模型会在前后加奇怪字符，简单截取 [ ... ] 之间部分
    start = output.find("[")
    end = output.rfind("]")
    if start >= 0 and end > start:
        output = output[start:end + 1]

    try:
        data = json.loads(output)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        print("⚠️ 无法解析 Qwen 输出为 JSON，原始输出：")
        print(output)
        return []
    return []


# ========== 读写 & 缓存 ==========

def load_raw_candidates() -> List[str]:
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


# ========== 主流程 ==========

def main():
    candidates = load_raw_candidates()
    cache = load_cache()  # { raw: normalized or "" }

    # 过滤掉已经标注过的
    pending = [w for w in candidates if w not in cache]
    print(f"⏳ 需要 Qwen 标注的剩余候选词：{len(pending)} 个")

    if not pending:
        print("✅ 没有需要新增标注的候选词。")
    tokenizer, model = load_model_and_tokenizer()

    for i in range(0, len(pending), BATCH_SIZE):
        batch = pending[i:i + BATCH_SIZE]
        print(f"🛰️ 处理第 {i} ~ {i + len(batch) - 1} 个候选词...")

        user_prompt = build_user_prompt_for_batch(batch)

        try:
            output = call_qwen(tokenizer, model, SYSTEM_PROMPT, user_prompt)
        except Exception as e:
            print("❌ 调用 Qwen 失败：", e)
            print("⚠️ 建议稍后重试，缓存不会丢失。")
            break

        records = parse_qwen_output_to_dicts(output)
        if not records:
            print("⚠️ 本批结果为空或解析失败，跳过这批。")
        else:
            # 写入 cache
            for rec in records:
                raw = rec.get("raw", "").strip()
                normalized = rec.get("normalized", "").strip()
                if raw:
                    cache[raw] = normalized

        save_cache(cache)
        time.sleep(SLEEP_BETWEEN_BATCH)

    # 生成最终 vocab：去掉空字符串 + 去重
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