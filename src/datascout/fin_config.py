"""What we extract and the rules we apply. Everything an interviewer might ask "why?" about lives here.

IMPORTANT: the XBRL tag lists below are my best knowledge of common tags, NOT verified against live filings.
Run `datascout fin pull` then `datascout fin check`: any company/metric/year with no value under these tags is
reported as MISSING. We never substitute a similar-sounding metric. If a gap is real, inspect that company's
filing, then add the correct tag here (order = priority).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MetricSpec:
    label: str
    tags: tuple[str, ...]     # us-gaap tags in priority order; the first one that has data for a period wins
    description: str


METRICS: dict[str, MetricSpec] = {
    "revenue": MetricSpec(
        "Revenue",
        ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
        "Total net revenue for the fiscal year (annual, USD).",
    ),
    "rd_expense": MetricSpec(
        "Research and development expense",
        ("ResearchAndDevelopmentExpense",),
        "Annual research and development expense (USD), as reported on the income statement.",
    ),
    "operating_income": MetricSpec(
        "Operating income (loss)",
        ("OperatingIncomeLoss",),
        "Annual operating income; negative values are operating losses (USD).",
    ),
}

DEFAULT_COMPANIES = ("NVDA", "AMD", "MSFT")
DEFAULT_FY_RANGE = (2023, 2025)

# How a period end date maps to the company's own fiscal-year label.
#   end_year                 FY is named for the calendar year in which it ENDS (NVIDIA FY2025 ends Jan 2025;
#                            Microsoft FY2024 ends Jun 2024; AMD FY2024 ends Dec 2024).
#   end_year_early_jan_prev  52/53-week filers whose year can end in the first days of January: label = year - 1.
# The quality check "contiguity" catches a wrong choice (gaps or overlaps between consecutive years).
FY_RULES = {"NVDA": "end_year", "AMD": "end_year", "MSFT": "end_year"}
DEFAULT_FY_RULE = "end_year"

ANNUAL_FORMS = ("10-K", "10-K/A")
ANNUAL_DAYS = (350, 380)   # 52 weeks = 364, 53 weeks = 371, calendar year = 365/366

# 10-K items we index for text retrieval
SECTIONS = {
    "1": "Business",
    "1A": "Risk Factors",
    "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
}
MIN_SECTION_CHARS = 500
