# retrieval
import faiss
import numpy as np
import json
from pathlib import Path

# embedding + rerank
from FlagEmbedding import BGEM3FlagModel, FlagReranker

# llm
from transformers import AutoTokenizer, AutoModelForCausalLM

class RecipeRAGAgent:
    def __init__(
        self,
        index_path=None,
        meta_path=None,
        embed_model_name="BAAI/bge-m3",
        rerank_model_name="BAAI/bge-reranker-base",
        llm_path=None,
        device="cuda",
    ):
        agent_dir = Path(__file__).resolve().parent
        rag_dir = agent_dir.parent / "RAG"
        project_root = agent_dir.parent.parent.parent

        self.index_path = Path(index_path) if index_path else rag_dir / "recipes_faiss.index"
        self.meta_path = Path(meta_path) if meta_path else rag_dir / "recipes_meta.jsonl"
        self.llm_path = Path(llm_path) if llm_path else project_root / "Qwen3-0.6B"

        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found at {self.index_path}")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Recipe metadata not found at {self.meta_path}")
        if not self.llm_path.exists():
            raise FileNotFoundError(f"LLM weights not found at {self.llm_path}")

        # FAISS
        self.index = faiss.read_index(str(self.index_path))

        # meta
        self.recipes = []
        with open(self.meta_path, "r", encoding="utf-8") as f:
            for line in f:
                self.recipes.append(json.loads(line))

        # embedding
        self.embedder = BGEM3FlagModel(embed_model_name, use_fp16=True)

        # reranker
        self.reranker = FlagReranker(rerank_model_name, use_fp16=True)

        # LLM
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.llm_path), trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.llm_path),
            device_map="auto",
            torch_dtype="bfloat16",
            trust_remote_code=True,
        )

    def retrieve(self, query: str, top_k: int = 20):
        # embed query
        out = self.embedder.encode(
            [query],
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        q_emb = np.asarray(out["dense_vecs"], dtype="float32")
        faiss.normalize_L2(q_emb)

        # search
        scores, idxs = self.index.search(q_emb, top_k)

        candidates = []
        for i, s in zip(idxs[0], scores[0]):
            rec = self.recipes[i]
            rec["score"] = float(s)
            candidates.append(rec)

        return candidates
    
    def rerank(self, query: str, candidates, top_k: int = 5):
        pairs = [
            (query, f"{c['name']} 食材：{'、'.join(c['ingredients'])}")
            for c in candidates
        ]

        scores = self.reranker.compute_score(pairs)

        reranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        return [c for c, _ in reranked[:top_k]]

    def build_prompt(self, user_query: str, recipes):
        recipe_text = []
        for i, r in enumerate(recipes, 1):
            recipe_text.append(
                f"{i}. {r['name']}\n"
                f"   食材：{'、'.join(r['ingredients'])}\n"
                f"   做法：{'；'.join(r['steps'][:3])}"
            )

        system_prompt = (
            "你是一个【菜单规划助手】。\n"
            "只能基于【给定菜谱】进行推荐，不允许编造新菜名或新搭配。\n"
            "如果无法满足用户条件，请如实说明。\n"
            "输出必须是 JSON。"
        )

        user_prompt = f"""
            用户需求：
            {user_query}

            可用菜谱：
            {chr(10).join(recipe_text)}

            请从中选择合适的菜谱，生成推荐结果。
            """

        return system_prompt, user_prompt

    def generate(self, system_prompt, user_prompt, max_new_tokens=512):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
        ).to(self.model.device)

        outputs = self.model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def run(self, user_query: str):
        candidates = self.retrieve(user_query, top_k=20)
        reranked = self.rerank(user_query, candidates, top_k=5)

        system_prompt, user_prompt = self.build_prompt(user_query, reranked)
        result = self.generate(system_prompt, user_prompt)

        return result

agent = RecipeRAGAgent()

query = "减脂，鸡胸肉，不吃油炸，适合晚餐"
out = agent.run(query)

print(out)
