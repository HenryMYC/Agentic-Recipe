import json
from pathlib import Path
from typing import List, Optional

import torch
import typer
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..config import ProjectConfig
from ..grpo_tasks import heuristic_reward

try:
    from trl import GRPOConfig, GRPOTrainer

    TRL_AVAILABLE = True
except Exception:
    TRL_AVAILABLE = False


def build_prompt(state: str, question: str) -> str:
    return (
        "你是资深家庭厨师，结合用户画像和需求回答。\n"
        f"状态: {state}\n"
        f"问题: {question}\n"
        "回答要求: 提供菜名、推荐理由、用料、步骤、替换建议和安全提醒。"
    )


def generate_candidates(
    model,
    tokenizer,
    prompt: str,
    num_generations: int,
    max_new_tokens: int = 256,
) -> List[str]:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        do_sample=True,
        top_p=0.9,
        temperature=0.8,
        max_new_tokens=max_new_tokens,
        num_return_sequences=num_generations,
    )
    return [tokenizer.decode(out, skip_special_tokens=True) for out in outputs]


def bootstrap_rewards(
    config: ProjectConfig,
    max_tasks: Optional[int],
    num_generations: int,
) -> Path:
    sft_dir = config.paths.sft_output_dir
    model = AutoModelForCausalLM.from_pretrained(
        sft_dir,
        torch_dtype=torch.bfloat16 if config.training.bf16 else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(sft_dir, trust_remote_code=True)
    ds = load_dataset("json", data_files=str(config.paths.grpo_tasks_path), split="train")
    if max_tasks:
        ds = ds.select(range(min(max_tasks, len(ds))))
    scored_path = config.paths.grpo_output_dir / "scored.jsonl"
    scored_path.parent.mkdir(parents=True, exist_ok=True)
    with open(scored_path, "w", encoding="utf-8") as f:
        for record in ds:
            prompt = build_prompt(record["state"], record["question"])
            candidates = generate_candidates(model, tokenizer, prompt, num_generations=num_generations)
            rewards = [
                heuristic_reward(c, record["persona"], config.grpo.reward_weights) for c in candidates
            ]
            best_idx = int(torch.tensor(rewards).argmax())
            best = candidates[best_idx]
            out = {
                "prompt": prompt,
                "response": best,
                "reward": rewards[best_idx],
                "persona": record["persona"],
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    return scored_path


def train_with_trl(
    config: ProjectConfig,
    scored_dataset_path: Path,
) -> None:
    if not TRL_AVAILABLE:
        typer.echo("TRL not available; skipping GRPO trainer run. Install trl to enable.")
        return
    tokenizer = AutoTokenizer.from_pretrained(config.paths.sft_output_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        config.paths.sft_output_dir,
        torch_dtype=torch.bfloat16 if config.training.bf16 else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    ref_model = AutoModelForCausalLM.from_pretrained(
        config.paths.sft_output_dir,
        torch_dtype=torch.bfloat16 if config.training.bf16 else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    ds = load_dataset("json", data_files=str(scored_dataset_path), split="train")
    grpo_cfg = GRPOConfig(
        **{
            "output_dir": str(config.paths.grpo_output_dir),
            "learning_rate": config.training.learning_rate,
            "per_device_train_batch_size": config.training.per_device_train_batch_size,
            "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
            "max_steps": config.training.max_steps or 500,
            "logging_steps": config.training.logging_steps,
            "bf16": config.training.bf16,
        }
    )
    trainer = GRPOTrainer(
        model=model,
        ref_model=ref_model,
        reward_funcs=None,
        args=grpo_cfg,
        train_dataset=ds,
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(config.paths.grpo_output_dir)


def main(
    config_path: str = typer.Option("config/default_config.json", help="JSON config path."),
    max_tasks: Optional[int] = typer.Option(2000, help="Max GRPO tasks to process."),
    num_generations: int = typer.Option(4, help="Number of rollouts per prompt."),
) -> None:
    cfg = ProjectConfig.load(config_path)
    scored_path = bootstrap_rewards(cfg, max_tasks=max_tasks, num_generations=num_generations)
    typer.echo(f"Scored candidates saved to {scored_path}")
    train_with_trl(cfg, scored_dataset_path=scored_path)


if __name__ == "__main__":
    typer.run(main)
