"""Hybrid retrieval: BM25 (lexical) + dense vectors (semantic), merged with Reciprocal Rank Fusion.

BM25 is great at exact terms (error codes, names, acronyms); embeddings are great at paraphrase.
RRF combines the two *rankings* (not raw scores, which live on incompatible scales).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .embeddings import Embedder
from .store import EmbedderMismatch, Store

Mode = Literal["hybrid", "bm25", "vector"]
RRF_K = 60  # standard constant from the original RRF paper


@dataclass
class Hit:
    chunk_id: int
    doc_id: str
    title: str
    section: str
    text: str
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # which retriever ranked it where (for debugging)
    meta: dict = field(default_factory=dict)

    def to_dict(self, max_chars: int | None = None) -> dict:
        text = self.text if max_chars is None or len(self.text) <= max_chars else self.text[:max_chars].rstrip() + "..."
        d = {"doc_id": self.doc_id, "title": self.title, "section": self.section, "text": text,
             "score": round(self.score, 4), "chunk_id": self.chunk_id}
        for k in ("ticker", "fiscal_year", "form", "item", "period_end", "filed", "accession", "source_url"):
            if k in self.meta:
                d[k] = self.meta[k]
        return d


def rrf(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


class Retriever:
    def __init__(self, store: Store, embedder: Embedder):
        self.store, self.embedder = store, embedder
        current = store.get_meta("embedder")
        if current is not None and current != f"{embedder.name}|{embedder.dim}":
            raise EmbedderMismatch(f"Index built with '{current}', querying with '{embedder.name}|{embedder.dim}'.")

    def _vector(self, query: str, limit: int, doc_ids: list[str] | None = None) -> list[tuple[int, float]]:
        ids, mat = self.store.vector_matrix()
        if doc_ids is not None and len(ids):
            mask = np.isin(ids, self.store.chunk_ids_for_docs(doc_ids))
            ids, mat = ids[mask], mat[mask]
        if len(ids) == 0:
            return []
        q = self.embedder.embed_queries([query])[0]
        sims = mat @ q
        top = np.argsort(-sims)[:limit]
        return [(int(ids[i]), float(sims[i])) for i in top]

    def search(self, query: str, k: int = 5, mode: Mode = "hybrid", candidates: int = 30,
               max_per_doc: int | None = None, filters: dict | None = None) -> list[Hit]:
        """`filters` restricts search by document metadata (ticker, fiscal_year, item, form) BEFORE ranking."""
        if not query.strip():
            return []
        doc_ids = self.store.doc_ids_matching(filters)
        bm = self.store.bm25(query, candidates, doc_ids) if mode in ("hybrid", "bm25") else []
        vec = self._vector(query, candidates, doc_ids) if mode in ("hybrid", "vector") else []

        if mode == "bm25":
            fused = {cid: s for cid, s in bm}
        elif mode == "vector":
            fused = {cid: s for cid, s in vec}
        else:
            fused = rrf([[cid for cid, _ in bm], [cid for cid, _ in vec]])

        bm_rank = {cid: r for r, (cid, _) in enumerate(bm, 1)}
        vec_rank = {cid: r for r, (cid, _) in enumerate(vec, 1)}
        ordered = sorted(fused, key=lambda cid: -fused[cid])
        rows = self.store.fetch_chunks(ordered)

        hits: list[Hit] = []
        per_doc: dict[str, int] = {}
        for cid in ordered:
            row = rows.get(cid)
            if row is None:
                continue
            if max_per_doc is not None and per_doc.get(row["doc_id"], 0) >= max_per_doc:
                continue
            per_doc[row["doc_id"]] = per_doc.get(row["doc_id"], 0) + 1
            ranks = {n: r[cid] for n, r in (("bm25", bm_rank), ("vector", vec_rank)) if cid in r}
            hits.append(Hit(cid, row["doc_id"], row["title"], row["section"], row["text"], fused[cid], ranks, row["meta"]))
            if len(hits) >= k:
                break
        return hits
