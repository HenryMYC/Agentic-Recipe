#!/usr/bin/env python
# -*- coding: ascii -*-
"""
LoRA SFT for Qwen3-0.6B, tuned for a 5090-class GPU (more memory than 3070).
- Uses larger per-device batch, bf16 if available, and optional packing when supported by TRL.
- Includes truncation helper so it works even if SFTTrainer lacks max_seq_length.
Run (example):
    python src/agentic_recipe/training/train_qwen3_recipes_sft_lora_5090.py \
        --train-file /path/to/sft_recipes_25k.jsonl \
        --output-dir /path/to/outputs/qwen3_recipes_sft_lora_5090
Environment quick-setup (conda, CUDA 12.4 wheel as an example for 5090):
    conda create -n recipe python=3.10 -y && conda activate recipe
    pip install --upgrade pip
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    pip install -r requirements.txt
"""

import argparse
import inspect
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

# Defaults (override by CLI flags)
BASE_MODEL = "Qwen/Qwen3-0.6B-Base"
DEFAULT_TRAIN_FILE = "E:/Agentic recipe/sft_recipes_25k.jsonl"
DEFAULT_OUTPUT_DIR = "E:/Agentic recipe/outputs/qwen3_recipes_sft_lora_5090"

# More aggressive settings for bigger GPU
MAX_SEQ_LEN = 1024
NUM_EPOCHS = 3
PER_DEVICE_BATCH_SIZE = 4      # larger than 3070 setup
GRAD_ACCUM_STEPS = 2           # effective batch = 8
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.03
LOGGING_STEPS = 20
SAVE_STEPS = 500
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA SFT for Qwen3-0.6B on 5090 GPU")
    parser.add_argument("--train-file", type=str, default=DEFAULT_TRAIN_FILE, help="Path to jsonl with messages field.")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Where to save LoRA adapter.")
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN, help="Max tokens per sample.")
    parser.add_argument("--batch-size", type=int, default=PER_DEVICE_BATCH_SIZE, help="Per-device batch size.")
    parser.add_argument("--grad-accum", type=int, default=GRAD_ACCUM_STEPS, help="Gradient accumulation steps.")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Training epochs.")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate.")
    parser.add_argument("--warmup-ratio", type=float, default=WARMUP_RATIO, help="Warmup ratio.")
    parser.add_argument("--use-bf16", action="store_true", help="Force bf16 if hardware supports.")
    parser.add_argument("--use-fp16", action="store_true", help="Force fp16 (default if bf16 off).")
    parser.add_argument("--packing", action="store_true", help="Enable packing if TRL supports it.")
    return parser.parse_args()


def truncate_dataset(dataset, tokenizer, max_length: int):
    """
    Apply chat template + truncation manually so it works even when SFTTrainer lacks max_seq_length.
    """
    def _map_fn(example):
        text = tokenizer.apply_chat_template(example["messages"], tokenize=False)
        tokens = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
        )
        ids = tokens["input_ids"]
        attn = tokens["attention_mask"]
        return {"input_ids": ids, "attention_mask": attn, "labels": ids}

    return dataset.map(_map_fn, remove_columns=dataset.column_names)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("🚀 LoRA SFT for Qwen3-0.6B (5090)")
    print(f"Train file: {args.train_file}")
    print(f"Output dir: {output_dir}")

    dataset = load_dataset("json", data_files=args.train_file, split="train")
    print(dataset)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    torch_dtype = torch.bfloat16 if args.use_bf16 and torch.cuda.is_available() else (
        torch.float16 if args.use_fp16 or torch.cuda.is_available() else torch.float32
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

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

    training_args_kwargs = dict(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=3,
        bf16=torch_dtype == torch.bfloat16,
        fp16=torch_dtype == torch.float16,
        gradient_checkpointing=True,
        optim="adamw_torch",
        report_to=None,
    )
    training_args = SFTConfig(**training_args_kwargs)

    trainer_kwargs = {
        "model": model,
        "train_dataset": dataset,
        "args": training_args,
        "peft_config": lora_config,
    }

    sft_params = inspect.signature(SFTTrainer.__init__).parameters
    if "tokenizer" in sft_params:
        trainer_kwargs["tokenizer"] = tokenizer
    if "max_seq_length" in sft_params:
        trainer_kwargs["max_seq_length"] = args.max_seq_len
    else:
        # Manual truncation if SFTTrainer does not support max_seq_length
        dataset_trunc = truncate_dataset(dataset, tokenizer, max_length=args.max_seq_len)
        trainer_kwargs["train_dataset"] = dataset_trunc
    if "packing" in sft_params:
        trainer_kwargs["packing"] = bool(args.packing)

    print("🏋️ Initializing SFTTrainer...")
    trainer = SFTTrainer(**trainer_kwargs)

    trainable_params, total_params = trainer.model.get_nb_trainable_parameters()
    print(
        f"Trainable params: {trainable_params:,} / {total_params:,} "
        f"({trainable_params/total_params*100:.4f}%)"
    )

    print("🎯 Starting training...")
    trainer.train()

    adapter_dir = output_dir / "lora_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    print("💾 Saving LoRA adapter & tokenizer...")
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"✅ Done! LoRA adapter saved to: {adapter_dir.resolve()}")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("⚠️ No GPU detected; training will be very slow.")
    main()
