import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Iterable, List, Optional


CONTROL_CHARS = "".join(map(chr, list(range(0, 32)) + list(range(127, 160))))
CONTROL_RE = re.compile(f"[{re.escape(CONTROL_CHARS)}]")


@dataclass
class Recipe:
    name: str
    dish: str
    description: str
    ingredients: List[str]
    steps: List[str]
    author: str
    keywords: List[str]

    def as_doc(self) -> str:
        """
        Build a RAG-friendly document string for embedding.
        """
        parts = [
            f"标题: {self.name}",
            f"映射菜: {self.dish}",
            f"作者: {self.author}",
        ]
        if self.description:
            parts.append(f"描述: {self.description}")
        if self.keywords:
            parts.append(f"关键词: {', '.join(self.keywords)}")
        if self.ingredients:
            parts.append("用料: " + "；".join(self.ingredients))
        if self.steps:
            joined = " / ".join(self.steps)
            parts.append(f"步骤: {joined}")
        return "\n".join(parts)


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\u3000", " ")
    text = CONTROL_RE.sub(" ", text)
    text = text.replace("\ufffd", "")
    return " ".join(text.split())


def normalize_list(values: Iterable[str], limit: Optional[int] = None) -> List[str]:
    cleaned = [clean_text(v) for v in values if clean_text(v)]
    if limit:
        return cleaned[:limit]
    return cleaned


def load_recipes(
    source: Path,
    sample_rate: float = 1.0,
    limit: Optional[int] = None,
    seed: int = 42,
) -> Generator[Recipe, None, None]:
    """
    Stream the large JSONL file without loading into memory.
    """
    rng = random.Random(seed)
    emitted = 0
    with source.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            if sample_rate < 1.0 and rng.random() > sample_rate:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            recipe = Recipe(
                name=clean_text(obj.get("name", "")),
                dish=clean_text(obj.get("dish", "")) or "Unknown",
                description=clean_text(obj.get("description", "")),
                ingredients=normalize_list(obj.get("recipeIngredient", [])),
                steps=normalize_list(obj.get("recipeInstructions", [])),
                author=clean_text(obj.get("author", "")),
                keywords=normalize_list(obj.get("keywords", []), limit=12),
            )
            yield recipe
            emitted += 1
            if limit and emitted >= limit:
                break


def build_personalized_instruction(recipe: Recipe, persona: str) -> str:
    return (
        "你是私人家庭厨师，输出适合以下画像的菜谱。\n"
        f"用户画像: {persona}\n"
        "限制: 明确标注忌口替换，保持步骤可操作。\n"
        f"菜名: {recipe.name} (映射: {recipe.dish})\n"
        f"描述: {recipe.description or '无'}\n"
        f"原始用料: {', '.join(recipe.ingredients)}\n"
        "输出: 简述菜品、给出配料清单、步骤、健康/设备替换建议。"
    )


def build_reward_state(recipe: Recipe, persona: str) -> str:
    return (
        f"persona={persona} | dish={recipe.dish} | name={recipe.name} | "
        f"keywords={','.join(recipe.keywords[:5])}"
    )
