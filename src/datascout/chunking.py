"""Structure-aware Markdown chunking.

Why not just split every N characters?  Splitting on headings keeps each chunk about
one topic and lets us store a section path ("Kafka > Delivery semantics") that we use
both for retrieval (it is embedded and BM25-indexed) and for citations.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Chunk:
    ord: int
    section: str
    text: str


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_title(text: str, fallback: str) -> str:
    in_fence = False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        m = HEADING_RE.match(line)
        if m and not in_fence and len(m.group(1)) == 1:
            return m.group(2).strip()
    return fallback


def split_sections(text: str, root: str = "") -> list[tuple[str, str]]:
    """Split markdown into (section_path, body) pairs. Headings inside code fences are ignored."""
    sections: list[tuple[str, list[str]]] = []
    stack: list[tuple[int, str]] = []
    current_path = root
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append((current_path, [body]))
        buf.clear()

    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue
        m = None if in_fence else HEADING_RE.match(line)
        if m:
            flush()
            level, title = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_path = " > ".join(t for _, t in stack)
        else:
            buf.append(line)
    flush()
    return [(p, b[0]) for p, b in sections]


def _hard_split(paragraph: str, max_chars: int, overlap: int) -> list[str]:
    """Use overlapping source spans once, always advancing even on long tokens."""
    pieces = []
    start = 0
    while start < len(paragraph):
        end = min(start + max_chars, len(paragraph))
        if end < len(paragraph):
            boundary = paragraph.rfind(" ", start + overlap + 1, end + 1)
            if boundary != -1:
                end = boundary
        part = paragraph[start:end].strip()
        if part:
            pieces.append(part)
        if end == len(paragraph):
            break
        start = end - overlap
        if overlap and not paragraph[start - 1].isspace():
            boundary = paragraph.find(" ", start, end)
            if boundary != -1:
                start = boundary + 1
        while start < len(paragraph) and paragraph[start].isspace():
            start += 1
    return pieces

def chunk_markdown(
    text: str,
    *,
    root: str = "",
    max_chars: int = 900,
    overlap: int = 120
) -> list[Chunk]:
    """Split Markdown into chunks without duplicating overlap."""

    if not 0 <= overlap < max_chars:
        raise ValueError("Invalid overlap or max_chars")

    chunks = []

    for section, body in split_sections(text, root=root):
        cur = ""

        for paragraph in re.split(r"\n\s*\n", body):
            p = paragraph.strip()

            if not p:
                continue

            if len(p) > max_chars:
                if cur:
                    chunks.append(Chunk(len(chunks), section, cur))
                    cur = ""

                for part in _hard_split(p, max_chars, overlap):
                    chunks.append(Chunk(len(chunks), section, part))

                continue

            if cur and len(cur) + 2 + len(p) > max_chars:
                chunks.append(Chunk(len(chunks), section, cur))

                budget = min(overlap, max_chars - len(p) - 2)
                tail = cur[-budget:] if budget > 0 else ""

                if tail and len(tail) < len(cur) and not cur[-budget - 1].isspace():
                    tail = tail.partition(" ")[2]

                cur = tail.strip()

            cur = f"{cur}\n\n{p}" if cur else p

        if cur:
            chunks.append(Chunk(len(chunks), section, cur))

    return chunks
