"""Local dense passage encoder, cross-encoder and resumable ID-mapped index builder."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter

from ..ingredients import ingredient, normalized
from .corpus import file_hash

MODELS = Path("outputs/models")
ENCODER = MODELS / "bge-m3"
RERANKER = MODELS / "bge-reranker-base"
TEMPLATE = "dish-ingredients-v1"


def check_openmp():
    """Avoid a process abort when two macOS wheels bundle separate OpenMP runtimes."""
    import os
    import sys
    from importlib.util import find_spec

    if sys.platform != "darwin":
        return
    torch, faiss = find_spec("torch"), find_spec("faiss")
    if not (torch and faiss and torch.origin and faiss.origin):
        return
    libs = [
        Path(torch.origin).parent / "lib" / "libomp.dylib",
        Path(faiss.origin).parent / ".dylibs" / "libomp.dylib",
    ]
    if all(p.exists() for p in libs) and not libs[0].samefile(libs[1]):
        paths = os.environ.get("DYLD_LIBRARY_PATH", "").split(os.pathsep)
        if not any((Path(p) / "libomp.dylib").is_file() for p in paths if p):
            raise RuntimeError(
                "检测到两份 macOS OpenMP 库。请在启动 Python 前执行 "
                f'export DYLD_LIBRARY_PATH="{libs[0].parent}"，详见 docs/phase3.5.md'
            )


def passage(dish, foods):
    return normalized(dish) + " " + " ".join(ingredient(x) for x in foods[:6])


class Model:
    def __init__(self, folder, *, cross=False, device="auto"):
        import torch
        from transformers import (
            AutoModel,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.cross = cross
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        self.device = device
        folder = Path(folder)
        self.tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
        loader = AutoModelForSequenceClassification if cross else AutoModel
        self.model = (
            loader.from_pretrained(
                str(folder),
                local_files_only=True,
                weights_only=True,
                dtype=torch.float32 if device == "cpu" else torch.float16,
            )
            .eval()
            .to(device)
        )

    def run(self, texts, query=None):
        import torch

        if self.cross != (query is not None):
            raise ValueError("wrong scoring mode")
        args = (texts,) if query is None else ([query] * len(texts), texts)
        batch = self.tokenizer(
            *args, truncation=True, max_length=96 if self.cross else 32, padding=True, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            out = self.model(**batch)
            result = (
                out.logits.flatten().float()
                if self.cross
                else torch.nn.functional.normalize(out.last_hidden_state[:, 0].float(), dim=-1)
            )
            return result.contiguous().cpu().numpy()


def model_fingerprint(folder):
    from hashlib import sha256

    files = sorted(
        p
        for p in Path(folder).iterdir()
        if p.suffix in {".json", ".bin", ".safetensors", ".model"} and p.is_file()
    )
    if not files:
        raise FileNotFoundError(folder)
    return sha256(json.dumps([(p.name, file_hash(p)) for p in files]).encode()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def build(root, folder, batch, device):
    check_openmp()
    import faiss
    import numpy as np

    if not (root / "rag.db").is_file() or batch < 1:
        raise ValueError("missing database or invalid batch size")
    with closing(sqlite3.connect(root / "rag.db")) as db:
        corpus = json.loads(db.execute("SELECT document FROM corpus_meta").fetchone()[0])
        if corpus != json.loads((root / "manifest.json").read_text()):
            raise ValueError("corpus manifest mismatch")
        rows = [
            (rid, passage(dish, json.loads(foods)))
            for rid, dish, foods in db.execute(
                "SELECT recipe_id,dish,ingredients_json FROM recipes ORDER BY recipe_id"
            )
        ]
    rows.sort(key=lambda x: (len(x[1]), x[0]))
    ids = np.asarray([i for i, _ in rows], dtype="int64")
    path = root / "recipes.faiss"
    checkpoint = root / "progress.json"
    scratch = root / "vectors.npy"
    if path.exists() or (root / "vectors.json").exists():
        raise FileExistsError("use a new output directory for a different build")
    encoder = Model(folder, device=device)
    dim = encoder.model.config.hidden_size
    desc = dict(
        corpus=corpus["version"],
        encoder=model_fingerprint(folder),
        template=TEMPLATE,
        count=len(rows),
        dimension=dim,
        device=encoder.device,
        batch=batch,
    )
    offset = 0
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state["config"] != desc:
            raise ValueError("resume configuration mismatch")
        offset = state["offset"]
        if type(offset) is not int or not 0 <= offset <= len(rows):
            raise ValueError("invalid resume offset")
    mmap = np.lib.format.open_memmap(
        scratch, mode="r+" if checkpoint.exists() else "w+", dtype=np.float32, shape=(len(rows), dim)
    )
    if mmap.shape != (len(rows), dim) or mmap.dtype != np.float32:
        raise ValueError("invalid checkpoint shape or type")
    for start in range(0, offset, batch):
        if not np.allclose(np.linalg.norm(mmap[start : min(start + batch, offset)], axis=1), 1, atol=1e-4):
            raise ValueError("invalid checkpoint embeddings")
    t0 = perf_counter()
    for i in range(offset, len(rows), batch):
        texts = [s for _, s in rows[i : i + batch]]
        emb = encoder.run(texts)
        if not np.isfinite(emb).all() or not np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-4):
            raise ValueError("invalid embedding")
        mmap[i : i + len(texts)] = emb
        if i == offset or (i // batch) % 16 == 0 or i + batch >= len(rows):
            mmap.flush()
            done = i + len(texts)
            save(checkpoint, dict(config=desc, offset=done))
            print(
                encoder.device,
                done,
                len(rows),
                round((done - offset) / (perf_counter() - t0), 1),
                "recipes/s",
                flush=True,
            )
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
    index.add_with_ids(np.asarray(mmap), ids)
    tmp = root / "recipes.faiss.part"
    faiss.write_index(index, str(tmp))
    desc["sha256"] = file_hash(tmp)
    tmp.replace(path)
    save(root / "vectors.json", desc)
    print(desc)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/xcf"))
    p.add_argument("--encoder", type=Path, default=ENCODER)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    build(args.root, args.encoder, args.batch, args.device)


if __name__ == "__main__":
    main()
