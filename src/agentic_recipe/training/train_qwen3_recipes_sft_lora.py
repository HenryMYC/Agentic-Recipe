#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
TRL SFTTrainer + LoRA fine-tuning for Qwen3-0.6B on recipe data.
Dataset: jsonl with {"messages": [...]}
GPU: single RTX 3070 recommended.
"""

import inspect
import os
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

# ===================== 配置 =====================

BASE_MODEL = "Qwen/Qwen3-0.6B-Base"

# 你的 SFT 数据文件路径
TRAIN_FILE = "E:/Agentic recipe/sft_recipes_25k.jsonl"

OUTPUT_DIR = "E:/Agentic recipe/outputs/qwen3_recipes_sft_lora"

# LoRA 配置
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# 最大序列长度
MAX_SEQ_LEN = 1024

# 训练轮次 & batch 设置
NUM_EPOCHS = 3
PER_DEVICE_BATCH_SIZE = 1          # 3070 建议先 1 开始
GRAD_ACCUM_STEPS = 8               # 等效 batch_size = 1 * 8 = 8

LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.03
LOGGING_STEPS = 20
SAVE_STEPS = 500

# 是否使用 fp16（3070 支持 fp16，不支持 bf16）
USE_FP16 = True


# ===================== 主逻辑 =====================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("🚀 LoRA SFT for Qwen3-0.6B on recipe data")

    # 1. 加载数据
    print("📊 Loading dataset...")
    dataset = load_dataset(
        "json",
        data_files=TRAIN_FILE,
        split="train",
    )
    print(dataset)
    print(f"Sample example[0] keys: {dataset[0].keys()}")

    # 2. 加载 tokenizer & 模型
    print(f"🤖 Loading base model: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        use_fast=False,  # Qwen 系列一般用 slow 更稳
        trust_remote_code=True,
    )

    # 确保 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if USE_FP16 else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )

    model.gradient_checkpointing_enable()
    model.config.use_cache = False  # 训练时关闭缓存防止报错

    # 3. LoRA 配置
    print("🔧 Configuring LoRA...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 4. SFTConfig（相当于 TrainingArguments）
    print("⚙️ Setting up training config...")
    training_args_kwargs = dict(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=3,
        bf16=False,
        fp16=USE_FP16,
        gradient_checkpointing=True,
        optim="adamw_torch",
        report_to=None,  # 不用 wandb 等日志
    )
    training_args = SFTConfig(**training_args_kwargs)

    # 5. 初始化 SFTTrainer
    print("🏋️ Initializing SFTTrainer...")
    trainer_kwargs = {
        "model": model,
        "train_dataset": dataset,
        "args": training_args,
        "peft_config": lora_config,  # TRL 自动封装为 PeftModel
    }

    # 对齐不同 TRL 版本的入参
    sft_params = inspect.signature(SFTTrainer.__init__).parameters
    if "tokenizer" in sft_params:
        trainer_kwargs["tokenizer"] = tokenizer
    if "max_seq_length" in sft_params:
        trainer_kwargs["max_seq_length"] = MAX_SEQ_LEN
    if "packing" in sft_params:
        trainer_kwargs["packing"] = False  # 对话数据不打包更稳

    trainer = SFTTrainer(**trainer_kwargs)

    trainable_params, total_params = trainer.model.get_nb_trainable_parameters()
    print(
        f"Trainable params: {trainable_params:,} / {total_params:,} "
        f"({trainable_params/total_params*100:.4f}%)"
    )

    # 6. 开始训练
    print("🎯 Starting training...")
    trainer.train()

    # 7. 保存 LoRA 适配器（推荐单独目录）
    adapter_dir = Path(OUTPUT_DIR) / "lora_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    print("💾 Saving LoRA adapter & tokenizer...")
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    print(f"✅ Done! LoRA adapter saved to: {adapter_dir.resolve()}")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("⚠️ 警告：当前没有检测到 GPU，训练会非常慢")
    main()
