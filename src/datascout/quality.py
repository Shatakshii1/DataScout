"""Data-quality checks on the resolved financial table. Run after every pull; errors fail the command (exit code 1).

Philosophy: report gaps, never paper over them. A missing value stays missing and is visible to the assistant, which
must then say "not available" instead of guessing.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

from .fin_config import METRICS
from .fin_store import FinStore


@dataclass(frozen=True)
class Issue:
    severity: str   # "error" | "warn" | "info"
    check: str
    subject: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.severity.upper():5}] {self.check:<18} {self.subject}: {self.detail}"


def run_checks(store: FinStore, tickers: list[str], fy_start: int, fy_end: int) -> list[Issue]:
    issues: list[Issue] = []
    for ticker in tickers:
        if store.get_company(ticker) is None:
            issues.append(Issue("error", "company_missing", ticker, "not in the database; run `datascout fin pull`"))
            continue
        rows = store.metric_rows(ticker)
        by_metric: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_metric[r["metric"]].append(r)

        for metric, spec in METRICS.items():
            have = by_metric.get(metric, [])
            years = defaultdict(list)
            for r in have:
                years[r["fiscal_year"]].append(r)

            for fy in range(fy_start, fy_end + 1):                                    # 1. coverage
                if fy not in years:
                    issues.append(Issue("error", "missing", f"{ticker} {metric} FY{fy}",
                                        f"no annual 10-K value under tags {list(spec.tags)} (company may use a custom tag)"))
            for fy, rs in years.items():                                              # 2. one value per fiscal year
                if len(rs) > 1:
                    issues.append(Issue("error", "duplicate_fy", f"{ticker} {metric} FY{fy}",
                                        f"{len(rs)} different periods map to this fiscal year: "
                                        + ", ".join(f"{r['period_start']}..{r['period_end']}" for r in rs)))
            ordered = sorted(have, key=lambda r: r["period_end"])
            for prev, cur in zip(ordered, ordered[1:]):                               # 3. contiguity
                expected = date.fromisoformat(prev["period_end"]) + timedelta(days=1)
                if date.fromisoformat(cur["period_start"]) != expected:
                    issues.append(Issue("warn", "contiguity", f"{ticker} {metric}",
                                        f"FY{prev['fiscal_year']} ends {prev['period_end']} but FY{cur['fiscal_year']} starts "
                                        f"{cur['period_start']} (gap/overlap: a year may be missing or mislabeled)"))
            for r in have:                                                            # 4. sanity
                if metric in ("revenue", "rd_expense") and r["value"] < 0:
                    issues.append(Issue("error", "negative_value", f"{ticker} {metric} FY{r['fiscal_year']}", f"value {r['value']}"))
                if r["restated"]:                                                     # 5. restatements are info, not errors
                    issues.append(Issue("info", "restated", f"{ticker} {metric} FY{r['fiscal_year']}",
                                        f"{r['n_versions']} distinct values reported; using latest filing {r['filed']} ({r['accession']})"))

        rev = {r["fiscal_year"]: r["value"] for r in by_metric.get("revenue", [])}
        for r in by_metric.get("rd_expense", []):
            if rev.get(r["fiscal_year"]) and r["value"] > rev[r["fiscal_year"]]:
                issues.append(Issue("warn", "rd_gt_revenue", f"{ticker} FY{r['fiscal_year']}", "R&D exceeds revenue; verify tags"))
    return issues
