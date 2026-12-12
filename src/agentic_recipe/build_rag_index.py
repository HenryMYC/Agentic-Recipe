import json
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import typer
from flagembedding import BGEM3FlagModel
from tqdm import tqdm

from .config import ProjectConfig
from .data_utils import Recipe, load_recipes


def embed_batch(model: BGEM3FlagModel, texts, batch_size: int) -> np.ndarray:
    outputs = model.encode(
        texts,
        batch_size=batch_size,
        max_length=512,
        return_dense=True,
        return_sparse=False,
        normalize_embeddings=True,
    )
    return np.array(outputs["dense_vecs"], dtype=np.float32)


def build_rag_index(
    config: ProjectConfig,
    sample_rate: float,
    limit: Optional[int],
) -> None:
    model = BGEM3FlagModel(config.models.bge_embedding, use_fp16=True, device="cuda" if faiss.get_num_gpus() > 0 else "cpu")
    recipe_iter = load_recipes(
        source=config.paths.dataset_path,
        sample_rate=sample_rate,
        limit=limit,
    )
    batch_size = config.rag.index_batch_size
    index = None
    meta_path = config.paths.rag_index_dir / "metadata.jsonl"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if meta_path.exists():
        meta_path.unlink()
    pbar = tqdm(desc="Indexing recipes", unit="recipe")
    docs_batch = []
    metas_batch = []

    def flush_batches():
        nonlocal docs_batch, metas_batch, index
        if not docs_batch:
            return index
        embs = embed_batch(model, docs_batch, batch_size=batch_size)
        faiss.normalize_L2(embs)
        if index is None:
            index = faiss.IndexFlatIP(embs.shape[1])
        index.add(embs)
        with open(meta_path, "a", encoding="utf-8") as meta_f:
            for meta in metas_batch:
                meta_f.write(json.dumps(meta, ensure_ascii=False) + "\n")
        docs_batch, metas_batch = [], []
        return index

    for recipe in recipe_iter:
        doc = recipe.as_doc()
        docs_batch.append(doc)
        metas_batch.append(
            {
                "name": recipe.name,
                "dish": recipe.dish,
                "author": recipe.author,
                "keywords": recipe.keywords[:8],
                "doc": doc[:512],
            }
        )
        pbar.update(1)
        if len(docs_batch) >= batch_size:
            index = flush_batches()
    index = flush_batches()
    pbar.close()

    if index is None:
        raise RuntimeError("No recipes were loaded; check dataset path or sampling settings.")

    faiss.write_index(index, str(config.paths.rag_index_dir / "index.faiss"))


def main(
    config_path: str = typer.Option("config/default_config.json", help="Path to JSON config."),
    sample_rate: float = typer.Option(1.0, help="Sampling ratio for indexing."),
    limit: Optional[int] = typer.Option(None, help="Max records to index."),
) -> None:
    cfg = ProjectConfig.load(config_path)
    cfg.paths.ensure()
    cfg.paths.rag_index_dir.mkdir(parents=True, exist_ok=True)
    build_rag_index(cfg, sample_rate=sample_rate, limit=limit)
    typer.echo(f"RAG index saved to {cfg.paths.rag_index_dir}")


if __name__ == "__main__":
    typer.run(main)
