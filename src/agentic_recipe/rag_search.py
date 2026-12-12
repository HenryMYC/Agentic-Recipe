import json
from pathlib import Path
from typing import List

import faiss
import numpy as np
from flagembedding import BGEM3FlagModel, FlagReranker

from .config import ProjectConfig


class RagSearcher:
    def __init__(self, config: ProjectConfig):
        self.config = config
        self.index = faiss.read_index(str(config.paths.rag_index_dir / "index.faiss"))
        self.metadata = self._load_metadata(config.paths.rag_index_dir / "metadata.jsonl")
        self.embedder = BGEM3FlagModel(
            config.models.bge_embedding,
            use_fp16=True,
            device="cuda" if faiss.get_num_gpus() > 0 else "cpu",
        )
        self.reranker = FlagReranker(config.models.llm_reranker, use_fp16=True)

    @staticmethod
    def _load_metadata(path: Path):
        metas = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    metas.append(json.loads(line))
        return metas

    def search(self, query: str, top_k: int, rerank_top_k: int) -> List[dict]:
        q_emb = self.embedder.encode(
            [query],
            return_dense=True,
            return_sparse=False,
            normalize_embeddings=True,
        )["dense_vecs"]
        q_emb = np.array(q_emb, dtype=np.float32)
        faiss.normalize_L2(q_emb)
        scores, idxs = self.index.search(q_emb, top_k)
        candidates = []
        for score, idx in zip(scores[0], idxs[0]):
            meta = dict(self.metadata[idx])
            meta["vector_score"] = float(score)
            candidates.append(meta)

        rerank_input = [(query, c["doc"]) for c in candidates]
        if rerank_input:
            rerank_scores = self.reranker.compute_score(rerank_input)
            for c, r_score in zip(candidates, rerank_scores):
                c["rerank_score"] = float(r_score)
            candidates.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
        return candidates[:rerank_top_k]


def tool_rag_search(
    config_path: str,
    query: str,
    top_k: int = 8,
    rerank_top_k: int = 4,
) -> List[dict]:
    cfg = ProjectConfig.load(config_path)
    searcher = RagSearcher(cfg)
    return searcher.search(query, top_k=top_k, rerank_top_k=rerank_top_k)
