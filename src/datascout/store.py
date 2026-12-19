"""SQLite storage: documents, chunks, BM25 full-text index (FTS5), vectors, and agent-run logs.

Design notes
* One connection per operation (tools run in worker threads; sqlite3 connections are not thread-safe).
* Vectors live as float32 BLOBs and are searched with a numpy matrix product, cached until the table changes.
  That is exact and fast up to ~100k chunks. Beyond that, swap this class for pgvector / sqlite-vec / Qdrant.
* The embedder identity is stored in `meta`; opening an index with a different embedder fails loudly instead
  of silently comparing vectors from different models.
"""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents(
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    body TEXT NOT NULL,
    n_chunks INTEGER NOT NULL,
    ingested_at TEXT NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    ord INTEGER NOT NULL,
    section TEXT NOT NULL,
    context TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, section, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS agent_runs(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    model TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    status TEXT NOT NULL,
    steps INTEGER NOT NULL,
    tool_calls INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    latency_s REAL NOT NULL
);
"""

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for", "and", "or", "do", "does",
    "how", "what", "why", "when", "which", "can", "i", "it", "that", "this", "with", "as", "at", "by", "my", "we",
}


FILTER_KEYS = ("ticker", "fiscal_year", "item", "form")  # metadata keys allowed in search filters


class EmbedderMismatch(RuntimeError):
    pass


@dataclass
class ChunkRecord:
    ord: int
    section: str
    context: str
    text: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fts_query(query: str) -> str | None:
    """Turn free text into a safe FTS5 OR-query (quotes every token so operators in user text can't break it)."""
    toks = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in _STOPWORDS and len(t) > 1]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(toks)) or None


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(self.path) == ":memory:":
            raise ValueError("Use a real file path; each operation opens its own connection.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._matrix_cache: tuple[tuple[int, int], np.ndarray, np.ndarray] | None = None
        with self._tx() as c:
            c.executescript(SCHEMA)
            cols = {r["name"] for r in c.execute("PRAGMA table_info(documents)")}
            if "meta" not in cols:  # databases created before metadata support
                c.execute("ALTER TABLE documents ADD COLUMN meta TEXT NOT NULL DEFAULT '{}'")

    # ---- connection helpers -------------------------------------------------
    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ---- meta / embedder guard ---------------------------------------------
    def get_meta(self, key: str) -> str | None:
        with closing(sqlite3.connect(self.path)) as c:
            row = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def ensure_embedder(self, name: str, dim: int, *, rebuild: bool = False) -> None:
        current = self.get_meta("embedder")
        if current is not None and current != f"{name}|{dim}":
            if not rebuild:
                raise EmbedderMismatch(
                    f"Index was built with embedder '{current}', but you are using '{name}|{dim}'. "
                    "Re-run ingest with --rebuild to re-embed everything."
                )
            self.wipe()
        with self._tx() as c:
            c.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('embedder',?)", (f"{name}|{dim}",))

    def wipe(self) -> None:
        with self._tx() as c:
            c.execute("DELETE FROM chunks_fts")
            c.execute("DELETE FROM chunks")
            c.execute("DELETE FROM documents")
            c.execute("DELETE FROM meta WHERE key='embedder'")

    # ---- documents ----------------------------------------------------------
    def fingerprints(self) -> dict[str, str]:
        with self._tx() as c:
            return {r["doc_id"]: r["fingerprint"] for r in c.execute("SELECT doc_id, fingerprint FROM documents")}

    def upsert_document(self, doc_id: str, title: str, body: str, fingerprint: str,
                        chunks: list[ChunkRecord], embeddings: np.ndarray, meta: dict | None = None) -> None:
        assert len(chunks) == len(embeddings)
        with self._tx() as c:
            self._delete_doc(c, doc_id)
            c.execute(
                "INSERT INTO documents(doc_id,title,fingerprint,body,n_chunks,ingested_at,meta) VALUES(?,?,?,?,?,?,?)",
                (doc_id, title, fingerprint, body, len(chunks), _now(), json.dumps(meta or {}, sort_keys=True)),
            )
            for ch, emb in zip(chunks, embeddings):
                cur = c.execute(
                    "INSERT INTO chunks(doc_id,ord,section,context,text,embedding) VALUES(?,?,?,?,?,?)",
                    (doc_id, ch.ord, ch.section, ch.context, ch.text, emb.astype(np.float32).tobytes()),
                )
                indexed = f"{ch.context}\n{ch.text}" if ch.context else ch.text
                c.execute("INSERT INTO chunks_fts(rowid,text,section) VALUES(?,?,?)", (cur.lastrowid, indexed, ch.section))

    @staticmethod
    def _delete_doc(c: sqlite3.Connection, doc_id: str) -> None:
        c.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id=?)", (doc_id,))
        c.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        c.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))

    def delete_document(self, doc_id: str) -> None:
        with self._tx() as c:
            self._delete_doc(c, doc_id)

    def list_documents(self) -> list[dict]:
        with self._tx() as c:
            rows = c.execute("SELECT doc_id,title,n_chunks,ingested_at FROM documents ORDER BY doc_id").fetchall()
        return [dict(r) for r in rows]

    def get_document(self, doc_id: str) -> dict | None:
        with self._tx() as c:
            row = c.execute("SELECT doc_id,title,body,n_chunks,ingested_at,meta FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["meta"] = json.loads(d["meta"])
        return d

    def stats(self) -> dict:
        with self._tx() as c:
            d = c.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            ch = c.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"documents": d, "chunks": ch, "embedder": self.get_meta("embedder")}

    # ---- retrieval primitives ----------------------------------------------
    def vector_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """(chunk_ids, matrix) cached until the chunks table changes."""
        with self._tx() as c:
            sig = tuple(c.execute("SELECT COUNT(*), COALESCE(MAX(id),0) FROM chunks").fetchone())
            if self._matrix_cache and self._matrix_cache[0] == sig:
                return self._matrix_cache[1], self._matrix_cache[2]
            rows = c.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
        if not rows:
            ids, mat = np.zeros(0, np.int64), np.zeros((0, 0), np.float32)
        else:
            ids = np.array([r["id"] for r in rows], dtype=np.int64)
            mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        self._matrix_cache = (sig, ids, mat)  # type: ignore[assignment]
        return ids, mat

    def doc_ids_matching(self, filters: dict | None) -> list[str] | None:
        """Resolve metadata filters to doc_ids (None = no filtering). Keys are allow-listed; values are parameterized."""
        if not filters:
            return None
        clauses, params = [], []
        for key, val in filters.items():
            if val is None:
                continue
            if key not in FILTER_KEYS:
                raise ValueError(f"Unsupported filter '{key}'. Allowed: {', '.join(FILTER_KEYS)}")
            vals = list(val) if isinstance(val, (list, tuple, set)) else [val]
            if key == "ticker":
                vals = [str(v).upper() for v in vals]
            elif key == "fiscal_year":
                vals = [int(v) for v in vals]
            elif key == "item":
                vals = [str(v).upper() for v in vals]
            if not vals:
                continue
            clauses.append(f"json_extract(meta, '$.{key}') IN ({','.join('?' * len(vals))})")
            params.extend(vals)
        if not clauses:
            return None
        with self._tx() as c:
            rows = c.execute("SELECT doc_id FROM documents WHERE " + " AND ".join(clauses) + " ORDER BY doc_id", params).fetchall()
        return [r["doc_id"] for r in rows]

    def chunk_ids_for_docs(self, doc_ids: list[str]) -> np.ndarray:
        if not doc_ids:
            return np.zeros(0, np.int64)
        with self._tx() as c:
            rows = c.execute(f"SELECT id FROM chunks WHERE doc_id IN ({','.join('?' * len(doc_ids))})", doc_ids).fetchall()
        return np.array([r["id"] for r in rows], dtype=np.int64)

    def bm25(self, query: str, limit: int, doc_ids: list[str] | None = None) -> list[tuple[int, float]]:
        q = fts_query(query)
        if q is None:
            return []
        sql = "SELECT rowid, bm25(chunks_fts, 1.0, 2.0) AS s FROM chunks_fts WHERE chunks_fts MATCH ?"
        params: list = [q]
        if doc_ids is not None:  # pre-filter (not post-filter) so selective filters don't starve the candidate list
            if not doc_ids:
                return []
            sql += f" AND rowid IN (SELECT id FROM chunks WHERE doc_id IN ({','.join('?' * len(doc_ids))}))"
            params.extend(doc_ids)
        sql += " ORDER BY s LIMIT ?"
        params.append(limit)
        with self._tx() as c:
            rows = c.execute(sql, params).fetchall()
        return [(r["rowid"], -r["s"]) for r in rows]  # flip sign: higher = better

    def fetch_chunks(self, ids: list[int]) -> dict[int, dict]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self._tx() as c:
            rows = c.execute(
                f"SELECT c.id, c.doc_id, d.title, c.section, c.text, d.meta FROM chunks c JOIN documents d USING(doc_id) WHERE c.id IN ({marks})",
                ids,
            ).fetchall()
        out = {}
        for r in rows:
            d = dict(r)
            d["meta"] = json.loads(d["meta"])
            out[d["id"]] = d
        return out

    # ---- observability ------------------------------------------------------
    def log_run(self, *, model: str, question: str, answer: str, status: str, steps: int,
                tool_calls: int, input_tokens: int, output_tokens: int, latency_s: float) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT INTO agent_runs(ts,model,question,answer,status,steps,tool_calls,input_tokens,output_tokens,latency_s)"
                " VALUES(?,?,?,?,?,?,?,?,?,?)",
                (_now(), model, question, answer, status, steps, tool_calls, input_tokens, output_tokens, round(latency_s, 3)),
            )

    def recent_runs(self, n: int = 10) -> list[dict]:
        with self._tx() as c:
            rows = c.execute("SELECT * FROM agent_runs ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        return [dict(r) for r in rows]
