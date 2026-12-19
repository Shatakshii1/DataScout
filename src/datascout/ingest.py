"""Incremental ingestion pipeline.

For each file: parse -> fingerprint -> (skip if unchanged) -> chunk -> [contextualize] -> embed -> upsert.

Idempotent by construction: re-running on the same folder does zero embedding work. The fingerprint covers the
content AND the pipeline config (chunk size, overlap, contextualization), so changing the config re-processes
documents instead of leaving a mix of old and new chunking in the index.
"""
from __future__ import annotations
from .cleaning import clean_filing
from . import chunking, cleaning
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .chunking import chunk_markdown, extract_title, sha256
from .embeddings import Embedder
from .store import ChunkRecord, Store

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}

Contextualizer = Callable[[str, str], str]  # (full_document_text, chunk_text) -> short context string

CONTEXT_PROMPT = (
    "Here is a chunk we want to situate within the whole document:\n<chunk>\n{chunk}\n</chunk>\n"
    "Give a short, succinct context (1-2 sentences) that situates this chunk within the overall document "
    "to improve search retrieval of the chunk. Answer with only the context."
)


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    chunks_embedded: int = 0

    def summary(self) -> str:
        return (f"added={len(self.added)} updated={len(self.updated)} unchanged={len(self.unchanged)} "
                f"removed={len(self.removed)} failed={len(self.failed)} chunks_embedded={self.chunks_embedded}")


def load_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("PDF support needs: pip install -e '.[pdf]'") from e
        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()
    return path.read_text(encoding="utf-8")


def load_meta(path: Path) -> dict:
    """Optional sidecar `<file>.meta.json` carries structured metadata (ticker, fiscal_year, item, source_url...)."""
    sidecar = path.with_name(path.name + ".meta.json")
    return json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}


def discover(root: Path) -> dict[str, Path]:
    """Map doc_id -> file. doc_id is the posix path relative to `root` (or the file name for a single file)."""
    root = root.resolve()
    if root.is_file():
        return {root.name: root}
    files = [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES]
    return {p.relative_to(root).as_posix(): p for p in files}


def make_contextualizer(model: str) -> Contextualizer:
    """Anthropic's 'Contextual Retrieval': have Claude write a short blurb situating each chunk in its document,
    then index blurb+chunk. Prompt caching keeps the repeated document cheap. Costs one API call per chunk."""
    import anthropic

    client = anthropic.Anthropic()

    def contextualize(doc_text: str, chunk_text: str) -> str:
        resp = client.messages.create(
            model=model,
            max_tokens=150,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": f"<document>\n{doc_text}\n</document>", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": CONTEXT_PROMPT.format(chunk=chunk_text)},
            ]}],
        )
        return "".join(b.text for b in resp.content if b.type == "text").strip()

    return contextualize


def ingest(store: Store, embedder: Embedder, root: str | Path, *, prune: bool = False, rebuild: bool = False,
           contextualizer: Contextualizer | None = None, max_chars: int = 900, overlap: int = 120,
           log: Callable[[str], None] = lambda _m: None) -> IngestReport:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    store.ensure_embedder(embedder.name, embedder.dim, rebuild=rebuild)

        # Fingerprint the transformation pipeline.
    pipeline = sha256(
        "".join(
            Path(m.__file__).read_text(encoding="utf8")
            for m in (chunking, cleaning)
        )
    )

    config = json.dumps(
        {
            "pipeline": pipeline,
            "max_chars": max_chars,
            "overlap": overlap,
            "ctx": contextualizer is not None
        },
        sort_keys=True
    )
    existing = store.fingerprints()
    files = discover(root)
    report = IngestReport()

    for doc_id, path in files.items():
        try:
            text = load_file(path)
            if not text.strip():
                raise ValueError("empty document")
            meta = load_meta(path)
            if meta.get("ticker") and meta.get("item"):
                text = clean_filing(text)

                if not text:
                    raise ValueError(
                        "No filing content after cleaning"
                    )
            fp = sha256(text + "|" + config + ("|" + json.dumps(meta, sort_keys=True) if meta else ""))
            if existing.get(doc_id) == fp:
                report.unchanged.append(doc_id)
                continue

            title = extract_title(text, fallback=path.stem.replace("_", " ").replace("-", " ").title())
            chunks = chunk_markdown(text, root=title, max_chars=max_chars, overlap=overlap)
            if not chunks:
                raise ValueError("no chunks produced")
            records = [
                ChunkRecord(c.ord, c.section, contextualizer(text, c.text) if contextualizer else "", c.text)
                for c in chunks
            ]
            to_embed = [f"{title} | {r.section}\n{r.context}\n{r.text}".strip() for r in records]
            vectors = embedder.embed_documents(to_embed)
            store.upsert_document(doc_id, title, text, fp, records, vectors, meta)
            report.chunks_embedded += len(records)
            (report.updated if doc_id in existing else report.added).append(doc_id)
            log(f"ingested {doc_id} ({len(records)} chunks)")
        except Exception as e:  # one bad file must not kill the whole run
            report.failed[doc_id] = f"{type(e).__name__}: {e}"
            log(f"FAILED {doc_id}: {e}")

    if prune and root.is_dir():
        for doc_id in set(existing) - set(files):
            store.delete_document(doc_id)
            report.removed.append(doc_id)
    return report
