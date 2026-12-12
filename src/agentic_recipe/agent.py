import json
from typing import Optional

import torch
import typer
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ProjectConfig
from .rag_search import RagSearcher


PROMPT_TEMPLATE = """你是私人家庭厨师，请根据用户画像给出菜谱推荐和步骤。
用户画像: {persona}
用户问题: {query}
检索文档:
{docs}
输出要求: 先给推荐理由，再列配料、步骤，最后提供替换建议和安全提示。"""


class RecipeAgent:
    def __init__(self, config: ProjectConfig, adapter_path: Optional[str] = None):
        self.config = config
        self.searcher = RagSearcher(config)
        self.tokenizer = AutoTokenizer.from_pretrained(config.models.base_model, trust_remote_code=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            config.models.base_model,
            torch_dtype=torch.bfloat16 if config.training.bf16 else torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
        if adapter_path:
            self.model = PeftModel.from_pretrained(
                base_model,
                adapter_path,
                torch_dtype=torch.bfloat16 if config.training.bf16 else torch.float32,
            )
        else:
            self.model = base_model

    def build_docs_block(self, docs) -> str:
        lines = []
        for i, doc in enumerate(docs):
            lines.append(
                f"[{i+1}] {doc['name']} ({doc.get('dish','')})\n{doc.get('doc','')}"
            )
        return "\n\n".join(lines)

    def generate(
        self,
        query: str,
        persona: str,
        top_k: Optional[int] = None,
        rerank_top_k: Optional[int] = None,
        max_new_tokens: int = 256,
    ) -> str:
        top_k = top_k or self.config.rag.query_top_k
        rerank_top_k = rerank_top_k or self.config.rag.rerank_top_k
        docs = self.searcher.search(query, top_k=top_k, rerank_top_k=rerank_top_k)
        prompt = PROMPT_TEMPLATE.format(
            persona=persona,
            query=query,
            docs=self.build_docs_block(docs),
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            do_sample=True,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_p=0.9,
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


def main(
    config_path: str = typer.Option("config/default_config.json", help="JSON config path."),
    query: str = typer.Option("给我一道少油少盐的家常菜", help="User query."),
    persona: str = typer.Option("口味清淡，低油低盐，无花生", help="Persona/profile."),
    adapter_path: Optional[str] = typer.Option(None, help="Path to LoRA/GRPO adapter weights."),
) -> None:
    cfg = ProjectConfig.load(config_path)
    agent = RecipeAgent(cfg, adapter_path=adapter_path)
    answer = agent.generate(query=query, persona=persona)
    typer.echo("\n" + answer)


if __name__ == "__main__":
    typer.run(main)
