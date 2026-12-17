"""Recipe-level ranking for the versioned corpus. Raw, normalized, dense, fused and cross-encoder paths."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..knowledge.catalog import Catalog, RULE_VERSION, title_key
from ..knowledge.constraints import VERSION
from ..ingredients import normalized
from ..recipe_agent_v3.recipe_agent.rag_store import RAGStore, fuse_ranks
from .corpus import FORMAT, file_hash, terms
from .vectors import ENCODER, RERANKER, TEMPLATE, Model, check_openmp, model_fingerprint, passage

METHODS = ("raw", "chinese", "dense", "hybrid", "rerank", "adaptive")


class SearchResults(list):
    """Unconfirmed suggestions never enter the list of eligible recipe IDs."""

    def __init__(self, route):
        super().__init__()
        self.route = route
        self.suggestions = []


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
    def __init__(
        self,
        root,
        method="chinese",
        *,
        encoder=ENCODER,
        reranker=RERANKER,
        device="auto",
        suggestions=None,
        knowledge_dir=None,
    ):
        if method not in METHODS:
            raise ValueError("unknown retrieval method")
        root = Path(root)
        super().__init__(root / "rag.db")
        self.catalog = None
        self.knowledge_version = VERSION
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
            if knowledge_dir is not None:
                self.catalog = Catalog(knowledge_dir, self.index_version)
                self.knowledge_version = RULE_VERSION
            self.method = method
            self.order_by_title = True
            self.allow_suggestions = method == "adaptive" if suggestions is None else suggestions
            self.cross = None
            if method in ("dense", "hybrid", "rerank", "adaptive"):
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

    def close(self):
        if self.catalog:
            self.catalog.close()
        super().close()

    def references(self, ids):
        return {
            rid: dict(name=r.dish, original_title=r.name, ingredients=r.ingredients, steps=r.steps)
            for rid, r in self.fetch_recipes(ids).items()
        }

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

    def adaptive(self, query, view, k):
        if view not in {"how_to", "ingredient"} or not terms(query) or k <= 0:
            return [], "empty"
        lexical = self.lexical(query, view, max(k, 80))
        if view == "ingredient":
            return lexical[:k], "inventory"
        title = normalized(query)
        if lexical:
            ids = [rid for rid, _ in lexical]
            placeholders = ",".join("?" for _ in ids)
            rows = self.conn.execute(
                f"SELECT recipe_id,dish,name FROM recipes WHERE recipe_id IN ({placeholders})", ids
            )
            exact = {rid for rid, dish, name in rows if title in (normalized(dish), normalized(name))}
            if exact:
                # Keep the order inside both groups, including through skill score sorting.
                ordered = sorted(lexical, key=lambda hit: hit[0] not in exact)
                return [(rid, 1 / pos) for pos, (rid, _) in enumerate(ordered[:k], 1)], "exact"
        hits = fuse_ranks(self.dense(query, max(k, 80)), lexical)
        if self.order_by_title and hits:
            # Prefer a short title covering the description over noisy ingredient hits.
            # Limit to the fused head, without changing which IDs are retrieved.
            head = hits[:20]
            ids = [i for i, _ in head]
            placeholders = ",".join("?" for _ in ids)
            rows = self.conn.execute(
                f"SELECT recipe_id,dish FROM recipes WHERE recipe_id IN ({placeholders})", ids
            )
            names = {rid: set(normalized(name)) for rid, name in rows}
            letters = set(title)

            def score(hit):
                rid, prior = hit
                name = names[rid]
                return 2 * len(name & letters) / (len(name) + len(letters)) + 0.1 * prior

            ordered = sorted(head, key=score, reverse=True) + hits[len(head) :]
            hits = [(rid, 1 / i) for i, (rid, _) in enumerate(ordered, 1)]
        return hits[:k], "semantic"

    def rank(self, query, view, method, k=80):
        if method == "adaptive":
            return self.adaptive(query, view, k)[0]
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
        route = self.method
        exact = self.catalog.lookup(query) if self.catalog and view == "how_to" else []
        if exact:
            hits, route = [(rid, 1 / i) for i, rid in enumerate(exact[: max(80, k)], 1)], "entity"
        elif self.method == "adaptive":
            hits, route = self.adaptive(query, view, max(k, 80))
        else:
            hits = self.rank(query, view, self.method, max(k, 80))
        if self.catalog:
            hits, dish_ids = self.catalog.enrich(query, hits, route == "semantic")
        rows = self.fetch_recipes([i for i, _ in hits])
        # Never substitute a loosely related dish on a named lookup.
        title = normalized(query)
        selected = SearchResults(route)
        # A description can trigger a question, never an automatic substitution.
        allow_suggestions = (
            self.allow_suggestions
            and len(title) >= 5
            and re.search(r"用|怎么|一起|加|做的|的|口味|整条|裹|要|起来|出来|来炒", title)
        )
        overlap = {t for t in terms(query) if len(t) >= 2}
        for rid, score in hits:
            row = rows[rid]
            item = dict(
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
            if self.catalog:
                item["dish_id"] = dish_ids[rid]
            alias = self.catalog and title_key(query) == title_key(row.dish)
            if view == "how_to" and not alias and title not in (normalized(row.dish), normalized(row.name)):
                if (
                    allow_suggestions
                    and len(selected.suggestions) < k
                    and (
                        overlap.intersection(terms(row.dish))
                        or len(set(title) & set(normalized(row.dish))) >= 3
                    )
                ):
                    selected.suggestions.append(item)
                continue
            selected.append(item)
            if len(selected) == k:
                break
        if selected:
            selected.suggestions.clear()
        return selected
