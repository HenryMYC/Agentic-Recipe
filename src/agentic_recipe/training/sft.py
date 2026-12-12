from typing import Optional

import typer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from ..config import ProjectConfig


def format_example(example, tokenizer, max_length: int):
    text = (
        f"<|user|>\n{example['instruction']}\n"
        f"<|assistant|>\n{example['output']}"
    )
    tokenized = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


def run_sft(config: ProjectConfig, max_steps: Optional[int]) -> None:
    tokenizer = AutoTokenizer.from_pretrained(config.models.base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.models.base_model,
        trust_remote_code=True,
    )
    lora_cfg = LoraConfig(
        r=config.models.lora_r,
        lora_alpha=config.models.lora_alpha,
        lora_dropout=config.models.lora_dropout,
        target_modules=config.models.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()

    raw_ds = load_dataset("json", data_files=str(config.paths.sft_dataset_path), split="train")
    tokenized_ds = raw_ds.map(
        lambda ex: format_example(ex, tokenizer, config.models.max_seq_length),
        remove_columns=raw_ds.column_names,
    )

    args = TrainingArguments(
        output_dir=str(config.paths.sft_output_dir),
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        num_train_epochs=config.training.num_train_epochs,
        max_steps=max_steps if max_steps is not None else (config.training.max_steps or -1),
        warmup_ratio=config.training.warmup_ratio,
        logging_steps=config.training.logging_steps,
        save_steps=config.training.save_steps,
        bf16=config.training.bf16,
        weight_decay=0.01,
        optim="adamw_torch",
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(config.paths.sft_output_dir)
    tokenizer.save_pretrained(config.paths.sft_output_dir)


def main(
    config_path: str = typer.Option("config/default_config.json", help="JSON config path."),
    max_steps: Optional[int] = typer.Option(None, help="Override max steps."),
) -> None:
    cfg = ProjectConfig.load(config_path)
    run_sft(cfg, max_steps=max_steps)


if __name__ == "__main__":
    typer.run(main)
