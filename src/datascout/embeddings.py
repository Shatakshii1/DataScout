"""Embedding backends behind one tiny interface.

* FastEmbedEmbedder - real semantic embeddings, runs locally, free (needs `pip install -e ".[local-embeddings]"`).
* HashEmbedder      - deterministic feature-hashing vectors. NOT semantic: it exists so tests and CI run
                      offline with zero downloads. Never use it for real quality numbers.

Anthropic does not offer an embeddings model; the Claude docs point to Voyage AI. A VoyageEmbedder would be
a ~15 line class implementing the same two methods.
"""
from __future__ import annotations

import re
import zlib
from typing import Protocol

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_queries(self, texts: list[str]) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        toks = _TOKEN_RE.findall(text.lower())
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        v = np.zeros(self.dim, dtype=np.float32)
        for f in feats:
            h = zlib.crc32(f.encode())
            v[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.stack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dim), np.float32)

    embed_queries = embed_documents


class FastEmbedEmbedder:
    def __init__(self, model_name: str):
        try:
            from fastembed import TextEmbedding
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "fastembed is not installed. Run: pip install -e '.[local-embeddings]' "
                "(or set DATASCOUT_EMBEDDER=hash for the offline test embedder)."
            ) from e
        self._model = TextEmbedding(model_name=model_name)
        self.name = f"fastembed:{model_name}"
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return _normalize(np.array(list(self._model.embed(texts)), dtype=np.float32))

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return _normalize(np.array(list(self._model.query_embed(texts)), dtype=np.float32))


def get_embedder(backend: str, model_name: str) -> Embedder:
    if backend == "hash":
        return HashEmbedder()
    if backend == "fastembed":
        return FastEmbedEmbedder(model_name)
    raise ValueError(f"Unknown embedder backend: {backend!r} (use 'fastembed' or 'hash')")
