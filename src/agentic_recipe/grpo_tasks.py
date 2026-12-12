import json
import random
from typing import Dict, Optional, Tuple

import typer
from tqdm import tqdm

from .config import ProjectConfig
from .data_utils import Recipe, build_reward_state, load_recipes


def build_question(recipe: Recipe, persona: str) -> str:
    return (
        f"用户画像: {persona}\n"
        f"想吃的菜: {recipe.dish or recipe.name}\n"
        "请推荐并给出健康调整、替换建议和步骤。"
    )


def heuristic_reward(answer: str, persona: str, weights: Dict[str, float]) -> float:
    """Simple rule-based reward used to bootstrap GRPO."""
    score = 0.0
    lower = answer.lower()
    if "不" in answer or "避免" in answer:
        score += weights.get("safety", 0)
    if any(key in lower for key in ["低脂", "低盐", "控糖", "无花生", "不辣"]):
        score += weights.get("persona_fit", 0)
    if len(answer.split()) > 30:
        score += weights.get("coherence", 0)
    if "替换" in answer or "可以用" in answer:
        score += weights.get("diversity", 0)
    return min(score, 1.0)


def build_grpo_tasks(
    config: ProjectConfig,
    sample_rate: float,
    limit: Optional[int],
) -> None:
    rng = random.Random(2024)
    personas = config.data.persona_templates or ["日常家庭，均衡饮食"]
    reward_weights = config.grpo.reward_weights
    output_path = config.paths.grpo_tasks_path
    recipes = load_recipes(
        source=config.paths.dataset_path,
        sample_rate=sample_rate,
        limit=limit,
    )
    with open(output_path, "w", encoding="utf-8") as f:
        for recipe in tqdm(recipes, desc="Building GRPO tasks", unit="recipe"):
            persona = rng.choice(personas)
            state = build_reward_state(recipe, persona)
            question = build_question(recipe, persona)
            # Reference answer is optional; GRPO will generate its own candidates.
            ref = {
                "name": recipe.name,
                "dish": recipe.dish,
                "keywords": recipe.keywords[:5],
            }
            record = {
                "state": state,
                "question": question,
                "reference": ref,
                "persona": persona,
                "reward_weights": reward_weights,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    typer.echo(f"GRPO task set saved to {output_path}")


def main(
    config_path: str = typer.Option("config/default_config.json", help="JSON config path."),
    sample_rate: float = typer.Option(1.0, help="Sampling ratio for GRPO tasks."),
    limit: Optional[int] = typer.Option(None, help="Max records to export."),
) -> None:
    cfg = ProjectConfig.load(config_path)
    cfg.paths.ensure()
    build_grpo_tasks(cfg, sample_rate=sample_rate, limit=limit)


if __name__ == "__main__":
    typer.run(main)
