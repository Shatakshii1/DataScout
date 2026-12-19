"""Hand-checkable ground truth for the structured data, and the comparison of the database against it.

`eval/verified_values.csv` holds real reported figures (USD millions as printed in filings) with a source URL and a
confidence tier. `status` starts as `web_sourced`; after YOU open the 10-K and confirm a number, change it to
`hand_verified`. `datascout fin validate` then proves the pipeline reproduces the ground truth EXACTLY, including the
period end date (which is what verifies the fiscal-year labeling).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from .fin_store import FinStore

STATUSES = ("web_sourced", "hand_verified")
TIERS_STRONG = ("sec_primary", "sec_exhibit")      # straight from sec.gov


@dataclass(frozen=True)
class VerifiedValue:
    ticker: str
    metric: str
    fiscal_year: int
    period_end: str
    value_usd: int
    status: str
    source_tier: str
    source_url: str
    note: str = ""


@dataclass(frozen=True)
class ValidationResult:
    key: tuple[str, str, int]
    outcome: str     # match | value_mismatch | period_mismatch | missing_in_db
    expected: int
    actual: int | None
    detail: str

    @property
    def ok(self) -> bool:
        return self.outcome == "match"


def load_verified(path: str | Path) -> dict[tuple[str, str, int], VerifiedValue]:
    out: dict[tuple[str, str, int], VerifiedValue] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["status"] not in STATUSES:
                raise ValueError(f"Bad status {row['status']!r} (use one of {STATUSES}): {row}")
            v = VerifiedValue(row["ticker"].upper(), row["metric"], int(row["fiscal_year"]), row["period_end"],
                              int(Decimal(row["value_usd_millions"]) * 1_000_000), row["status"], row["source_tier"],
                              row["source_url"], row.get("note", ""))
            key = (v.ticker, v.metric, v.fiscal_year)
            if key in out:
                raise ValueError(f"Duplicate verified value for {key}")
            out[key] = v
    return out


def validate(store: FinStore, verified: dict[tuple[str, str, int], VerifiedValue],
             tickers: list[str] | None = None) -> list[ValidationResult]:
    results: list[ValidationResult] = []
    rows_cache: dict[str, dict[tuple[str, int], dict]] = {}
    for key, v in sorted(verified.items()):
        if tickers and v.ticker not in tickers:
            continue
        if v.ticker not in rows_cache:
            rows_cache[v.ticker] = {(r["metric"], r["fiscal_year"]): r for r in store.metric_rows(v.ticker)}
        row = rows_cache[v.ticker].get((v.metric, v.fiscal_year))
        if row is None:
            results.append(ValidationResult(key, "missing_in_db", v.value_usd, None,
                                            "no resolved value: check the XBRL tag for this metric / `datascout fin check`"))
        elif row["period_end"] != v.period_end:
            results.append(ValidationResult(key, "period_mismatch", v.value_usd, int(row["value"]),
                                            f"db period_end {row['period_end']} != expected {v.period_end} (fiscal-year labeling rule?)"))
        elif int(row["value"]) != v.value_usd:
            results.append(ValidationResult(key, "value_mismatch", v.value_usd, int(row["value"]),
                                            f"tag={row['tag']} accession={row['accession']} restated={bool(row['restated'])} "
                                            f"n_versions={row['n_versions']}: wrong tag, restatement, or wrong ground truth?"))
        else:
            results.append(ValidationResult(key, "match", v.value_usd, int(row["value"]), ""))
    return results
