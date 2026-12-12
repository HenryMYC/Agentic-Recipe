# build_recipe_index.py
"""
离线脚本：
- 读取 clean_recipes.jsonl
- 用 BGE-M3 编码成向量
- 建 FAISS 索引并保存
"""

import json
from pathlib import Path
from typing import List, Dict

import faiss
import numpy as np
from FlagEmbedding import BGEM3FlagModel


DATA_PATH = Path(r"E:\Agentic recipe\clean_recipes.jsonl")  # 你的菜谱数据（JSONL）
INDEX_OUT = Path("recipes_faiss.index")     # faiss 索引
EMB_OUT = Path("recipes_emb.npy")           # 原始向量（可选）
META_OUT = Path("recipes_meta.jsonl")       # 保存 id -> meta 映射

EMB_MODEL_NAME = "BAAI/bge-m3"


def load_recipes(path: Path) -> List[Dict]:
    """读取 JSONL：每行一条菜谱"""
    recipes: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                recipes.append(rec)
            except json.JSONDecodeError:
                continue
    return recipes


def build_text_for_embed(rec: Dict) -> str:
    """把菜名 + 标签 + 用料 + 步骤 拼成一个 embedding 文本"""
    name = rec.get("name", "")
    tags = " ".join(rec.get("tags", []))
    ing = "、".join(rec.get("ingredients", []))
    # 步骤太长没必要全上，截前几步
    steps = " ".join(rec.get("steps", [])[:3])
    return f"{name} {tags} 食材：{ing} 做法：{steps}"


def main():
    # 1) 读数据
    recipes = load_recipes(DATA_PATH)
    print(f"✅ 载入菜谱数量：{len(recipes)}")

    # 2) 准备文本
    texts = [build_text_for_embed(r) for r in recipes]

    # 3) 加载 BGE-M3
    print("🚀 加载 BGEM3FlagModel:", EMB_MODEL_NAME)
    model = BGEM3FlagModel(EMB_MODEL_NAME, use_fp16=True)  # 有 GPU 就用 fp16

    # 4) 编码一次就够了
    print("🔎 开始编码菜谱文本 ...")
    out = model.encode(
        texts,
        batch_size=64,
        max_length=512,          # 防止太长
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    embs = np.asarray(out["dense_vecs"], dtype="float32")

    # ✅ 手动归一化（做余弦相似度）
    # 方法1：numpy
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / (norms + 1e-12)

    dim = embs.shape[1]
    print("✅ 向量维度：", dim)

    # 5) 建 FAISS 索引（内积 + 归一化 = 余弦）
    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    print("✅ 已加入向量:", index.ntotal)

    # 6) 保存索引和 embedding
    faiss.write_index(index, str(INDEX_OUT))
    np.save(EMB_OUT, embs)
    print("💾 已保存索引:", INDEX_OUT)
    print("💾 已保存向量矩阵:", EMB_OUT)

    # 7) 保存 meta（后续 RAG 用来根据 id 找原始菜谱）
    print("💾 写出 meta 信息:", META_OUT)
    with META_OUT.open("w", encoding="utf-8") as f:
        for rid, rec in enumerate(recipes):
            rec_out = {
                "rec_id": rid,
                "name": rec.get("name"),
                "ingredients": rec.get("ingredients", []),
                "steps": rec.get("steps", []),
                "tags": rec.get("tags", []),
            }
            f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")

    print("🎉 索引构建完成！")


if __name__ == "__main__":
    main()
