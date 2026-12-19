"""10-K HTML -> plain text -> Items (1, 1A, 7, 7A) -> markdown documents + metadata sidecars.

The hard part is that every 10-K lists its Items twice: once in the table of contents (tiny spans) and once for real.
We find every "Item N" heading, measure the text between it and the next *different* Item heading, and keep the LONGEST
span per item. That skips the table of contents and most cross-references without per-company special cases.
If an item cannot be found or is suspiciously short it is reported, never silently dropped.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

from .edgar import EdgarClient, filing_index_url
from .fin_config import ANNUAL_FORMS, MIN_SECTION_CHARS, SECTIONS
from .facts import fiscal_year_for

_BLOCK = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section", "article", "title"}
_SKIP = {"script", "style", "head", "ix:header"}
ITEM_RE = re.compile(r"^\s*item\s*(\d{1,2}[abc]?)\s*[\.\:\-\u2013\u2014|]*\s*(.{0,120})$", re.IGNORECASE)


@dataclass(frozen=True)
class FilingRef:
    accession: str
    filing_date: str
    report_date: str
    form: str
    primary_doc: str


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self._skip += 1
        elif tag in _BLOCK:
            self.parts.append("\n\n")
        elif tag == "tr":
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in _SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in _BLOCK:
            self.parts.append("\n\n")
        elif tag == "tr":
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    ex = _Extractor()
    ex.feed(html)
    blocks: list[str] = []
    for line in "".join(ex.parts).replace("\xa0", " ").split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        line = re.sub(r"(\|\s*)+", "| ", line).strip(" |")
        if line:
            blocks.append(line)
    return "\n\n".join(blocks)


def split_items(text: str, wanted: tuple[str, ...] = tuple(SECTIONS)) -> dict[str, str]:
    blocks = text.split("\n\n")
    headings: list[tuple[int, str]] = []
    for i, b in enumerate(blocks):
        if len(b) <= 160 and (m := ITEM_RE.match(b)):
            headings.append((i, m.group(1).upper()))
    found: dict[str, str] = {}
    for key in wanted:
        best = ""
        for pos, (i, k) in enumerate(headings):
            if k != key:
                continue
            nxt = next((j for j, k2 in headings[pos + 1:] if k2 != key), len(blocks))
            body = "\n\n".join(blocks[i + 1:nxt]).strip()
            if len(body) > len(best):
                best = body
        if best:
            found[key] = best
    return found


def list_10k_filings(submissions: dict) -> list[FilingRef]:
    r = submissions.get("filings", {}).get("recent", {})
    cols = ("accessionNumber", "filingDate", "reportDate", "form", "primaryDocument")
    if not all(c in r for c in cols):
        return []
    return [FilingRef(*vals) for vals in zip(*(r[c] for c in cols)) if vals[3] in ANNUAL_FORMS]


def build_section_docs(client: EdgarClient, store, ticker: str, fy_range: tuple[int, int], out_dir: Path,
                       log=lambda m: None) -> list[str]:
    """Download annual reports in range, split them, and write one markdown doc (+ .meta.json) per Item. Returns doc_ids.

    Amendments: a company can file a 10-K/A that re-files the whole report to fix an error (this happened with AMD's
    FY2025 10-K). Rule: for each fiscal year, consider the original and all amendments newest-first and take each Item
    from the NEWEST filing that actually contains it. A Part-III-only amendment has no Items, so it is ignored for text.
    doc_ids stay `<TICKER>/FY<year>/10-K_item-<n>.md` regardless of which filing supplied the text; `meta.form` and
    `meta.accession` record the real source.
    """
    company = store.get_company(ticker)
    if company is None:
        raise ValueError(f"{ticker} not in database; run `datascout fin pull` first")
    cik, name = company["cik"], company["name"]
    subs = client.submissions(cik).json()

    by_year: dict[int, list[FilingRef]] = {}
    for ref in list_10k_filings(subs):
        fy = fiscal_year_for(date.fromisoformat(ref.report_date), company["fy_rule"])
        if fy_range[0] <= fy <= fy_range[1]:
            by_year.setdefault(fy, []).append(ref)

    written: list[str] = []
    for fy in sorted(by_year):
        candidates = sorted(by_year[fy], key=lambda r: (r.filing_date, r.accession), reverse=True)  # newest first
        parsed: dict[str, dict[str, str]] = {}
        for key, title in SECTIONS.items():
            chosen: tuple[FilingRef, str] | None = None
            for ref in candidates:
                if ref.accession not in parsed:
                    doc = client.filing_document(cik, ref.accession, ref.primary_doc)
                    parsed[ref.accession] = split_items(html_to_text(doc.content.decode("utf-8", errors="replace")))
                body = parsed[ref.accession].get(key, "")
                if len(body) >= MIN_SECTION_CHARS:
                    chosen = (ref, body)
                    break
            if chosen is None:
                msg = f"{ticker} FY{fy} Item {key} not found or too short in any of {len(candidates)} filing(s)"
                store.log_step("filings", f"{ticker} FY{fy} item {key}", "warn", msg)
                log("WARN " + msg)
                continue
            ref, body = chosen
            rel = f"{ticker}/FY{fy}/10-K_item-{key}.md"
            path = out_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            source_url = filing_index_url(cik, ref.accession)
            path.write_text(
                f"# {ticker} FY{fy} 10-K Item {key}: {title}\n\n"
                f"Company: {name}. Form {ref.form}. Fiscal year ended {ref.report_date}. Filed {ref.filing_date}. Source: {source_url}\n\n{body}\n",
                encoding="utf-8")
            Path(str(path) + ".meta.json").write_text(json.dumps({
                "ticker": ticker, "fiscal_year": fy, "form": ref.form, "item": key, "period_end": ref.report_date,
                "filed": ref.filing_date, "accession": ref.accession, "source_url": source_url}, indent=1), encoding="utf-8")
            written.append(rel)
            log(f"wrote {rel} from {ref.form} {ref.accession} ({len(body):,} chars)")
    return written
