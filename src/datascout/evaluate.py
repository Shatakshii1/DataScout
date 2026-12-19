"""Retrieval evaluation: does the right document show up, and how high?

Golden file (JSONL), one object per line:
  {"question": "...", "relevant_docs": ["kafka_delivery_semantics.md"]}

Metrics are computed at the DOCUMENT level (chunks collapsed to their parent document, first occurrence wins):
  Recall@k : fraction of questions where at least one relevant doc is in the top-k docs
  MRR      : mean of 1/rank of the first relevant doc (0 if absent)
"""
from __future__ import annotations

import json
from pathlib import Path

from .retrieval import Retriever

MODES = ("bm25", "vector", "hybrid")


def load_golden(path: str | Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        if "question" not in r:
            raise ValueError(f"Bad golden row: {r}")
    return rows


def resolve_rows(retriever: Retriever, golden: list[dict]) -> list[dict]:
    """Rows usable for retrieval eval: relevant_docs plus any docs matching `relevant_meta` (e.g. ticker+fiscal_year+item).
    Rows with no known relevant document (pure-SQL or unanswerable questions) are skipped."""
    usable = []
    for row in golden:
        rel = set(row.get("relevant_docs", []))
        if row.get("relevant_meta"):
            rel |= set(retriever.store.doc_ids_matching(row["relevant_meta"]) or [])
        if rel:
            usable.append({**row, "relevant_docs": sorted(rel)})
    return usable


def ranked_docs(retriever: Retriever, question: str, mode: str, depth: int = 30) -> list[str]:
    docs: list[str] = []
    for hit in retriever.search(question, k=depth, mode=mode):  # type: ignore[arg-type]
        if hit.doc_id not in docs:
            docs.append(hit.doc_id)
    return docs


def evaluate(retriever: Retriever, golden: list[dict], ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, dict[str, float]]:
    golden = resolve_rows(retriever, golden)
    results: dict[str, dict[str, float]] = {}
    for mode in MODES:
        recall = {k: 0 for k in ks}
        rr_total = 0.0
        for row in golden:
            relevant = set(row["relevant_docs"])
            docs = ranked_docs(retriever, row["question"], mode)
            first = next((i for i, d in enumerate(docs, 1) if d in relevant), None)
            for k in ks:
                if first is not None and first <= k:
                    recall[k] += 1
            rr_total += 1.0 / first if first else 0.0
        n = len(golden)
        results[mode] = {**{f"recall@{k}": recall[k] / n for k in ks}, "mrr": rr_total / n}
    return results


def to_markdown(results: dict[str, dict[str, float]], n_questions: int, embedder_name: str) -> str:
    cols = list(next(iter(results.values())).keys())
    lines = [f"Retrieval eval: {n_questions} questions, embedder `{embedder_name}`", "",
             "| mode | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for mode, m in results.items():
        lines.append(f"| {mode} | " + " | ".join(f"{m[c]:.3f}" for c in cols) + " |")
    return "\n".join(lines) + "\n"


def per_question(retriever: Retriever, golden: list[dict], ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, list[dict]]:
    """Per-question outcomes for every mode, so confidence intervals and paired comparisons are possible."""
    golden = resolve_rows(retriever, golden)
    out: dict[str, list[dict]] = {m: [] for m in MODES}
    for mode in MODES:
        for row in golden:
            docs = ranked_docs(retriever, row["question"], mode)
            first = next((i for i, d in enumerate(docs, 1) if d in set(row["relevant_docs"])), None)
            out[mode].append({"id": row.get("id"), "first": first, "rr": 1.0 / first if first else 0.0,
                              **{f"hit@{k}": float(first is not None and first <= k) for k in ks}})
    return out
