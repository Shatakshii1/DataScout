"""XBRL company facts -> annual observations -> one resolved value per fiscal period.

Two layers, on purpose:
  observations  append-only. Every annual value ever reported, with the filing it came from. Never overwritten.
  resolved      derived and rebuildable. One value per (company, metric, period) chosen by a documented rule.

RESOLUTION RULE (documented because interviewers will ask):
  For each (metric, period_start, period_end):
    1. Take the highest-priority tag (order in fin_config.METRICS) that has any annual 10-K value for that period.
       Resolving per PERIOD, not per company, means a company that switched tags mid-history has no holes.
    2. Among that tag's values, use the most recently filed one (ties: higher accession number).
    3. Record how many distinct values were reported and whether the value was restated.
  We NEVER trust the `fy`/`fp` fields in the SEC data to label a period: they describe the FILING, so a single 10-K
  stamps all three of its years with its own fy. Fiscal year is derived from the period end date + company rule.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from .fin_config import ANNUAL_DAYS, ANNUAL_FORMS, METRICS, MetricSpec


@dataclass(frozen=True)
class Observation:
    cik: int
    metric: str
    tag: str
    unit: str
    period_start: str
    period_end: str
    value: int | float
    accession: str
    form: str
    filed: str
    fy_reported: int | None
    fp_reported: str | None


@dataclass(frozen=True)
class ResolvedFact:
    metric: str
    fiscal_year: int
    period_start: str
    period_end: str
    value: int | float
    unit: str
    tag: str
    accession: str
    form: str
    filed: str
    n_versions: int
    restated: bool


def fiscal_year_for(period_end: date | str, rule: str) -> int:
    end = date.fromisoformat(period_end) if isinstance(period_end, str) else period_end
    if rule == "end_year":
        return end.year
    if rule == "end_year_early_jan_prev":
        return end.year - 1 if end.month == 1 and end.day <= 7 else end.year
    raise ValueError(f"Unknown fiscal-year rule: {rule}")


def extract_observations(cik: int, facts_json: dict, metrics: dict[str, MetricSpec] = METRICS) -> list[Observation]:
    """Annual, USD, 10-K facts for the configured tags. Only the standard us-gaap taxonomy is read; a metric the company
    reports only under a custom tag simply yields nothing (and `fin check` will say so)."""
    gaap = facts_json.get("facts", {}).get("us-gaap", {})
    lo, hi = ANNUAL_DAYS
    out: list[Observation] = []
    for metric, spec in metrics.items():
        for tag in spec.tags:
            for item in gaap.get(tag, {}).get("units", {}).get("USD", []):
                if "start" not in item or item.get("form") not in ANNUAL_FORMS:
                    continue
                days = (date.fromisoformat(item["end"]) - date.fromisoformat(item["start"])).days + 1
                if not lo <= days <= hi:
                    continue
                out.append(Observation(cik, metric, tag, "USD", item["start"], item["end"], item["val"], item["accn"],
                                       item["form"], item["filed"], item.get("fy"), item.get("fp")))
    return out


def resolve(observations: list[Observation], fy_rule: str, metrics: dict[str, MetricSpec] = METRICS) -> list[ResolvedFact]:
    groups: dict[tuple[str, str, str], list[Observation]] = defaultdict(list)
    for o in observations:
        groups[(o.metric, o.period_start, o.period_end)].append(o)
    out: list[ResolvedFact] = []
    for (metric, start, end), items in groups.items():
        priority = {t: i for i, t in enumerate(metrics[metric].tags)}
        best = min(priority[o.tag] for o in items)
        candidates = [o for o in items if priority[o.tag] == best]
        chosen = max(candidates, key=lambda o: (o.filed, o.accession))
        distinct = {o.value for o in candidates}
        out.append(ResolvedFact(metric, fiscal_year_for(end, fy_rule), start, end, chosen.value, chosen.unit, chosen.tag,
                                chosen.accession, chosen.form, chosen.filed, len(distinct), len(distinct) > 1))
    return sorted(out, key=lambda r: (r.metric, r.period_end))
