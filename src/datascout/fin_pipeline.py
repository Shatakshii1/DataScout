"""Orchestration for the structured-data pipeline. Each step is idempotent and logged, so a failure on one company
is recorded, the others continue, and re-running resumes cheaply (the HTTP cache means finished downloads are skipped)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from .edgar import EdgarClient, EdgarError
from .facts import extract_observations, resolve
from .fin_config import DEFAULT_FY_RULE, FY_RULES
from .fin_store import FinStore


def make_client(store: FinStore, cache_dir: str | Path = "data/raw/edgar", **kw) -> EdgarClient:
    ua = os.environ.get("SEC_USER_AGENT", "")
    return EdgarClient(ua, cache_dir, recorder=store.record_raw_file, **kw)


def rebuild_metrics(store: FinStore, ticker: str) -> int:
    """Recompute the resolved table from stored observations. No network. Use after changing a rule."""
    company = store.get_company(ticker)
    if company is None:
        raise ValueError(f"unknown ticker {ticker}")
    facts = resolve(store.observations(company["cik"]), company["fy_rule"])
    store.replace_metrics(company["cik"], facts)
    return len(facts)


def pull_company(client: EdgarClient, store: FinStore, ticker: str, tickers: dict[str, tuple[int, str]]) -> dict:
    ticker = ticker.upper()
    if ticker not in tickers:
        raise EdgarError(f"unknown ticker {ticker}")
    cik, name = tickers[ticker]
    store.upsert_company(cik, ticker, name, FY_RULES.get(ticker, DEFAULT_FY_RULE))
    raw = client.company_facts(cik)
    new_obs = store.insert_observations(extract_observations(cik, raw.json()), raw.raw_file_id)
    n_resolved = rebuild_metrics(store, ticker)
    return {"ticker": ticker, "cik": cik, "new_observations": new_obs, "resolved_rows": n_resolved, "from_cache": raw.from_cache}


def pull_all(client: EdgarClient, store: FinStore, tickers_to_pull: list[str], log: Callable[[str], None] = print) -> dict:
    tickers = client.ticker_map()
    results, failed = [], {}
    for t in tickers_to_pull:
        try:
            r = pull_company(client, store, t, tickers)
            store.log_step("pull_facts", t, "ok", str(r))
            results.append(r)
            log(f"{t}: +{r['new_observations']} observations, {r['resolved_rows']} resolved rows"
                f"{' (cached download)' if r['from_cache'] else ''}")
        except Exception as e:
            failed[t] = f"{type(e).__name__}: {e}"
            store.log_step("pull_facts", t, "failed", failed[t])
            log(f"{t}: FAILED {failed[t]}")
    return {"ok": results, "failed": failed}
