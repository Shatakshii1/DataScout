"""Polite SEC EDGAR client.

* Declares a User-Agent with contact info (SEC requires it) and refuses to start without an email in it.
* Client-side rate limit (default 2 requests/second, well under the SEC's 10/s cap).
* On-disk cache of every raw response + a provenance manifest (url, sha256, bytes, time) so each number
  in the database can be traced back to the exact bytes SEC sent us. Re-runs hit the cache, not the SEC.
* Retries 429/5xx with backoff (honoring Retry-After); other HTTP errors fail immediately and clearly.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
DOC_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{doc}"
FILING_INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/"

RETRY_STATUS = {429, 500, 502, 503, 504}


class EdgarError(RuntimeError):
    pass


@dataclass
class RawResponse:
    url: str
    content: bytes
    path: Path
    sha256: str
    from_cache: bool
    raw_file_id: int | None = None

    def json(self):
        return json.loads(self.content)


def filing_index_url(cik: int, accession: str) -> str:
    return FILING_INDEX_URL.format(cik=cik, acc_nodash=accession.replace("-", ""))


class EdgarClient:
    def __init__(self, user_agent: str, cache_dir: str | Path, *, min_interval: float = 0.5, max_retries: int = 4,
                 transport: httpx.BaseTransport | None = None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 recorder: Callable[[str, Path, str, int], int] | None = None):
        if "@" not in (user_agent or ""):
            raise ValueError("SEC requires a User-Agent with contact info, e.g. SEC_USER_AGENT='Jane Doe jane@school.edu'")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval, self.max_retries = min_interval, max_retries
        self._sleep, self._clock, self._recorder = sleep, clock, recorder
        self._last = float("-inf")
        self.network_calls = 0
        self._http = httpx.Client(headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
                                  transport=transport, timeout=30.0, follow_redirects=True)

    def close(self) -> None:
        self._http.close()

    # ---- core fetch -----------------------------------------------------------
    def _cache_path(self, url: str) -> Path:
        ext = ".json" if url.endswith(".json") else ".html"
        return self.cache_dir / (hashlib.sha256(url.encode()).hexdigest()[:24] + ext)

    def _wait(self) -> None:
        wait = self._last + self.min_interval - self._clock()
        if wait > 0:
            self._sleep(wait)
        self._last = self._clock()

    def get(self, url: str, *, refresh: bool = False) -> RawResponse:
        path = self._cache_path(url)
        if path.exists() and not refresh:
            content, cached = path.read_bytes(), True
        else:
            content, cached = self._download(url), False
            if path.exists():  # keep the previous raw bytes instead of overwriting history
                old = path.read_bytes()
                path.rename(path.with_name(f"{path.stem}.{hashlib.sha256(old).hexdigest()[:12]}{path.suffix}"))
            path.write_bytes(content)
        sha = hashlib.sha256(content).hexdigest()
        rid = self._recorder(url, path, sha, len(content)) if self._recorder else None
        return RawResponse(url, content, path, sha, cached, rid)

    def _download(self, url: str) -> bytes:
        for attempt in range(self.max_retries + 1):
            self._wait()
            self.network_calls += 1
            resp = self._http.get(url)
            if resp.status_code == 200:
                return resp.content
            if resp.status_code in RETRY_STATUS and attempt < self.max_retries:
                delay = float(resp.headers.get("Retry-After") or 0) or min(2.0 ** attempt, 30.0)
                self._sleep(delay)
                continue
            raise EdgarError(f"GET {url} failed: HTTP {resp.status_code}")
        raise EdgarError(f"GET {url} failed after {self.max_retries} retries")  # pragma: no cover

    # ---- endpoints --------------------------------------------------------------
    def ticker_map(self) -> dict[str, tuple[int, str]]:
        data = self.get(TICKERS_URL).json()
        return {v["ticker"].upper(): (int(v["cik_str"]), v["title"]) for v in data.values()}

    def company_facts(self, cik: int) -> RawResponse:
        return self.get(FACTS_URL.format(cik=cik))

    def submissions(self, cik: int) -> RawResponse:
        return self.get(SUBMISSIONS_URL.format(cik=cik))

    def filing_document(self, cik: int, accession: str, primary_doc: str) -> RawResponse:
        return self.get(DOC_URL.format(cik=cik, acc_nodash=accession.replace("-", ""), doc=primary_doc))
