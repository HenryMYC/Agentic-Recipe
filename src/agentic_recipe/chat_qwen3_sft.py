#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
加载 Qwen3-0.6B + 你训练好的 LoRA adapter，
做菜谱问答 / 菜单推荐的推理 demo。
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "E:\Agentic recipe\Qwen3-0.6B"   # 或 "Qwen/Qwen3-0.6B-Base"
LORA_ADAPTER_DIR = "E:\Agentic recipe\outputs\qwen3_recipes_sft_lora\lora_adapter"

def load_model_with_lora():
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    # 把 LoRA 适配器加载到基础模型上
    model = PeftModel.from_pretrained(
        base_model,
        LORA_ADAPTER_DIR,
    )
    model.eval()
    return tokenizer, model


def chat_once(tokenizer, model, history, user_input):
    messages = history + [{"role": "user", "content": user_input}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,  # 菜谱助手一般不需要长篇推理
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
        )

    new_tokens = generated_ids[0][inputs.input_ids.shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return response


def main():
    print("🚀 加载 Qwen3-0.6B + LoRA 菜谱适配器...")
    tokenizer, model = load_model_with_lora()
    print("✅ 模型就绪，可以体验【菜谱助手】效果了\n")

    history = [
        {"role": "system", "content": "你是一名专业营养师兼家庭厨师，擅长根据用户的食材、口味和健康目标推荐菜谱。"}
    ]

    while True:
        user_input = input("你：").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        response = chat_once(tokenizer, model, history, user_input)
        print(f"菜谱助手：{response}\n")

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("⚠️ 没检测到 GPU，推理会比较慢。")
    main()
