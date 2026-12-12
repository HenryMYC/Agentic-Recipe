import json
import random
from typing import Optional

import typer
from tqdm import tqdm

from .config import ProjectConfig
from .data_utils import Recipe, build_personalized_instruction, load_recipes


def recipe_to_target(recipe: Recipe, persona: str) -> str:
    """Deterministic target response used for SFT."""
    lines = [
        f"菜品: {recipe.name}",
        f"适配画像: {persona}",
        "推荐理由: 基于原菜谱做健康化和个性化调整。",
    ]
    if recipe.ingredients:
        lines.append("配料清单: " + "；".join(recipe.ingredients))
    if recipe.steps:
        numbered = "; ".join([f"{idx+1}. {step}" for idx, step in enumerate(recipe.steps)])
        lines.append(f"烹饪步骤: {numbered}")
    lines.append("替换建议: 可根据忌口替换同类食材，保持口味和质地。")
    return "\n".join(lines)


def build_sft_dataset(
    config: ProjectConfig,
    sample_rate: float,
    limit: Optional[int],
) -> None:
    personas = config.data.persona_templates
    rng = random.Random(1234)
    output_path = config.paths.sft_dataset_path
    recipes = load_recipes(
        source=config.paths.dataset_path,
        sample_rate=sample_rate,
        limit=limit,
    )
    with open(output_path, "w", encoding="utf-8") as f:
        for recipe in tqdm(recipes, desc="Building SFT dataset", unit="recipe"):
            if not personas:
                persona = "默认画像：日常家庭，均衡饮食"
            else:
                persona = rng.choice(personas)
            prompt = build_personalized_instruction(recipe, persona)
            target = recipe_to_target(recipe, persona)
            record = {
                "instruction": prompt,
                "output": target,
                "meta": {"dish": recipe.dish, "name": recipe.name, "persona": persona},
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    typer.echo(f"SFT dataset written to {output_path}")


def main(
    config_path: str = typer.Option("config/default_config.json", help="JSON config path."),
    sample_rate: float = typer.Option(1.0, help="Sampling ratio for SFT data."),
    limit: Optional[int] = typer.Option(None, help="Max records to dump."),
) -> None:
    cfg = ProjectConfig.load(config_path)
    cfg.paths.ensure()
    build_sft_dataset(cfg, sample_rate=sample_rate, limit=limit)


if __name__ == "__main__":
    typer.run(main)
