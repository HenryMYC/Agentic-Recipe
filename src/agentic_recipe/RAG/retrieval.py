"""Recipe-level ranking for the versioned corpus. Raw, normalized, dense, fused and cross-encoder paths."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..ingredients import normalized
from ..recipe_agent_v3.recipe_agent.rag_store import RAGStore, fuse_ranks
from .corpus import FORMAT, file_hash, terms
from .vectors import ENCODER, RERANKER, TEMPLATE, Model, check_openmp, model_fingerprint, passage

METHODS = ("raw", "chinese", "dense", "hybrid", "rerank")


def verify_index(meta, corpus, encoder_hash, checksum, dimension, ids, expected):
    if (
        meta["corpus"] != corpus["version"]
        or meta["template"] != TEMPLATE
        or meta["encoder"] != encoder_hash
        or meta["sha256"] != checksum
        or dimension != meta["dimension"]
        or meta["count"] != corpus["recipes"]
        or len(ids) != len(expected)
        or set(ids) != set(expected)
    ):
        raise ValueError("incompatible corpus, FAISS IDs, checksum or encoder")


class CorpusStore(RAGStore):
    def __init__(self, root, method="chinese", *, encoder=ENCODER, reranker=RERANKER, device="auto"):
        if method not in METHODS:
            raise ValueError("unknown retrieval method")
        root = Path(root)
        super().__init__(root / "rag.db")
        try:
            self.conn.execute("PRAGMA query_only=ON")
            row = self.conn.execute("SELECT document FROM corpus_meta").fetchone()
            if row is None:
                raise ValueError("missing corpus manifest")
            self.manifest = json.loads(row[0])
            if (
                self.manifest["format"] != FORMAT
                or json.loads((root / "manifest.json").read_text()) != self.manifest
            ):
                raise ValueError("corpus manifest mismatch")
            self.index_version = self.manifest["version"]
            self.method = method
            self.cross = None
            if method in ("dense", "hybrid", "rerank"):
                check_openmp()
                import faiss

                meta = json.loads((root / "vectors.json").read_text())
                path = root / "recipes.faiss"
                checksum = file_hash(path)
                if checksum != meta["sha256"]:
                    raise ValueError("FAISS checksum mismatch")
                index = faiss.read_index(str(path))
                if (
                    not isinstance(index, faiss.IndexIDMap2)
                    or index.metric_type != faiss.METRIC_INNER_PRODUCT
                ):
                    raise ValueError("expected normalized IDMap2 inner product index")
                expected = [r[0] for r in self.conn.execute("SELECT recipe_id FROM recipes")]
                verify_index(
                    meta,
                    self.manifest,
                    model_fingerprint(encoder),
                    checksum,
                    index.d,
                    faiss.vector_to_array(index.id_map).tolist(),
                    expected,
                )
                self.index = index
                self.embedder = Model(encoder, device=device)
            if method == "rerank":
                self.cross = Model(reranker, cross=True, device=device)
        except Exception:
            self.close()
            raise

    def lexical(self, query, view, k, raw=False):
        if raw:
            hits = self.fts_search(query, views={view}, k=k)
        else:
            tokens = terms(query)[:32]
            if not tokens:
                return []
            self.calls["fts"] += 1
            match = " OR ".join(f'"{t}"' for t in tokens)
            hits = self.conn.execute(
                """SELECT rowid,-bm25(chinese) AS s FROM chinese
               WHERE chinese MATCH ? AND view=? ORDER BY s DESC,rowid LIMIT ?""",
                (match, view, k),
            )
        return [(qid // 10, score) for qid, score in hits]

    def vector_search(self, query, *, views, k=60):
        # Parent interface returns query view IDs, whereas FAISS stores recipe IDs.
        if not views or k <= 0:
            return []
        suffix = 2 if "ingredient" in views else 1 if "how_to" in views else None
        if suffix is None:
            return []
        return [(rid * 10 + suffix, score) for rid, score in self.dense(query, k)]

    def dense(self, query, k):
        if self.index is None:
            raise RuntimeError("向量检索需要加载 FAISS 索引")
        self.calls["vector"] += 1
        emb = self.embedder.run([normalized(query)])
        scores, ids = self.index.search(emb, min(k, self.index.ntotal))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i > 0]

    def rerank(self, query, hits, n=20):
        if not hits:
            return []
        refs = self.fetch_recipes([i for i, _ in hits[:n]])
        passages = [passage(refs[i].dish, refs[i].ingredients) for i, _ in hits[:n]]
        self.calls["rerank"] += 1
        scores = self.cross.run(passages, query=normalized(query))
        order = sorted(range(len(passages)), key=lambda j: (-scores[j], j))
        return [(hits[j][0], float(n - pos)) for pos, j in enumerate(order)] + hits[n:]

    def rank(self, query, view, method, k=80):
        if view not in {"how_to", "ingredient"} or not terms(query) or k <= 0:
            return []
        if method == "raw":
            return self.lexical(query, view, k, raw=True)
        if method == "chinese":
            return self.lexical(query, view, k)
        if method == "dense":
            return self.dense(query, k)
        if method not in ("hybrid", "rerank"):
            raise ValueError("unknown method")
        hits = fuse_ranks(self.dense(query, k), self.lexical(query, view, k))[:k]
        return self.rerank(query, hits) if method == "rerank" else hits

    def search(self, query, *, views, k):
        # No validated nutritional metadata is available in this corpus.
        if "health" in views or not views.intersection({"how_to", "ingredient"}) or k <= 0:
            return []
        self.calls["search"] += 1
        view = "ingredient" if "ingredient" in views else "how_to"
        if view == "how_to":
            query = re.sub(r"(?:怎么做|的做法|家常做法)$", "", query).strip()
        hits = self.rank(query, view, self.method, max(k, 80))
        rows = self.fetch_recipes([i for i, _ in hits])
        # Never substitute a loosely related dish on a named lookup.
        title = normalized(query)
        selected = []
        for rid, score in hits:
            row = rows[rid]
            if view == "how_to" and title not in (normalized(row.dish), normalized(row.name)):
                continue
            selected.append(
                dict(
                    qv_id=10 * rid + (2 if view == "ingredient" else 1),
                    view=view,
                    dish=row.dish,
                    recipe_id=rid,
                    name=row.name,
                    ingredients=row.ingredients,
                    steps=row.steps,
                    score=score,
                    query=query,
                )
            )
            if len(selected) == k:
                break
        return selected
