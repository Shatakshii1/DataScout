"""A tiny, SYNTHETIC SEC EDGAR for tests. Fictional companies, invented numbers, "(FIXTURE)" in every name.

Deliberate edge cases (each is exercised by a test):
  ACME  fiscal year ends late January, FY2025 is a 53-week (371-day) year.
        revenue FY2023 exists ONLY under the old tag SalesRevenueNet (tag-switch hole test).
        R&D FY2024 was RESTATED in a later 10-K. Comparatives repeat each year with fy = the FILING's year.
        Also contains 10-Q quarterly + 9-month facts, and a non-USD fact, which must be ignored.
  BETA  June fiscal year, clean data, identical comparatives repeated across filings (no restatement).
  GAMA  calendar year; revenue only under a custom (non us-gaap) tag => genuinely missing; has an operating LOSS.
"""
from __future__ import annotations

import json

import httpx

ACME, BETA, GAMA, DELT = 1000001, 1000002, 1000003, 1000004


def fact(start, end, val, accn, filed, fy, form="10-K", fp="FY"):
    return {"start": start, "end": end, "val": val, "accn": accn, "fy": fy, "fp": fp, "form": form, "filed": filed}


def company_facts(cik, name, gaap: dict, other: dict | None = None) -> dict:
    facts = {"us-gaap": {tag: {"label": tag, "units": units} for tag, units in gaap.items()}}
    if other:
        facts.update(other)
    return {"cik": cik, "entityName": name, "facts": facts}


# ---- ACME -------------------------------------------------------------------------
A23, A24, A25 = "0001000001-23-000010", "0001000001-24-000010", "0001000001-25-000010"
P23, P24, P25 = ("2022-01-31", "2023-01-29"), ("2023-01-30", "2024-01-28"), ("2024-01-29", "2025-02-02")
F23, F24, F25 = "2023-03-01", "2024-03-01", "2025-03-03"

ACME_FACTS = company_facts(ACME, "ACME SEMICONDUCTOR CORP (FIXTURE)", {
    "SalesRevenueNet": {"USD": [fact(*P23, 26000, A23, F23, 2023)]},
    "Revenues": {"USD": [
        fact(*P24, 60000, A24, F24, 2024), fact(*P24, 60000, A25, F25, 2025), fact(*P25, 130000, A25, F25, 2025),
        fact("2024-01-29", "2024-04-28", 28000, "0001000001-24-000050", "2024-05-30", 2025, "10-Q", "Q1"),
        fact("2024-01-29", "2024-10-27", 95000, "0001000001-24-000090", "2024-11-27", 2025, "10-Q", "Q3"),
    ]},
    "ResearchAndDevelopmentExpense": {
        "USD": [fact(*P23, 2000, A23, F23, 2023), fact(*P23, 2000, A24, F24, 2024), fact(*P23, 2000, A25, F25, 2025),
                fact(*P24, 2400, A24, F24, 2024), fact(*P24, 2450, A25, F25, 2025),   # restated in the FY25 10-K
                fact(*P25, 3100, A25, F25, 2025)],
        "EUR": [fact(*P25, 999999, A25, F25, 2025)],
    },
    "OperatingIncomeLoss": {"USD": [fact(*P23, 4200, A23, F23, 2023), fact(*P24, 20000, A24, F24, 2024), fact(*P25, 80000, A25, F25, 2025)]},
})

# ---- BETA -------------------------------------------------------------------------
B23, B24, B25 = "0001000002-23-000100", "0001000002-24-000100", "0001000002-25-000100"
Q23, Q24, Q25 = ("2022-07-01", "2023-06-30"), ("2023-07-01", "2024-06-30"), ("2024-07-01", "2025-06-30")
G23, G24, G25 = "2023-08-01", "2024-07-30", "2025-07-30"
RCT = "RevenueFromContractWithCustomerExcludingAssessedTax"


def _series(vals, periods, accns, filed, years):
    """Each filing reports its own year plus identical comparatives of earlier years (like a real 10-K)."""
    out = []
    for i, (acc, fl, fy) in enumerate(zip(accns, filed, years)):
        for j in range(i + 1):
            out.append(fact(*periods[j], vals[j], acc, fl, fy))
    return out


BETA_FACTS = company_facts(BETA, "BETA SOFTWARE INC (FIXTURE)", {
    RCT: {"USD": _series([200000, 245000, 281000], [Q23, Q24, Q25], [B23, B24, B25], [G23, G24, G25], [2023, 2024, 2025])},
    "ResearchAndDevelopmentExpense": {"USD": _series([25000, 29000, 32000], [Q23, Q24, Q25], [B23, B24, B25], [G23, G24, G25], [2023, 2024, 2025])},
    "OperatingIncomeLoss": {"USD": _series([83000, 109000, 128000], [Q23, Q24, Q25], [B23, B24, B25], [G23, G24, G25], [2023, 2024, 2025])},
})

# ---- GAMA -------------------------------------------------------------------------
GA = ["0001000003-24-000005", "0001000003-25-000005", "0001000003-26-000005"]
GF = ["2024-02-20", "2025-02-20", "2026-02-20"]
R23, R24, R25 = ("2023-01-01", "2023-12-31"), ("2024-01-01", "2024-12-31"), ("2025-01-01", "2025-12-31")
GAMA_FACTS = company_facts(GAMA, "GAMA DEVICES LTD (FIXTURE)", {
    "ResearchAndDevelopmentExpense": {"USD": [fact(*R23, 500, GA[0], GF[0], 2023), fact(*R24, 700, GA[1], GF[1], 2024), fact(*R25, 900, GA[2], GF[2], 2025)]},
    "OperatingIncomeLoss": {"USD": [fact(*R23, -300, GA[0], GF[0], 2023), fact(*R24, -150, GA[1], GF[1], 2024), fact(*R25, 100, GA[2], GF[2], 2025)]},
}, other={"gama": {"NetSales": {"units": {"USD": [fact(*R23, 5000, GA[0], GF[0], 2023)]}}}})

# ---- DELT: calendar year; FY2025 10-K was AMENDED (full re-filing with a corrected MD&A, like AMD's FY2025 10-K/A);
#      FY2024 has a Part-III-only 10-K/A that contains no Items and must not replace the original text. -------------
D24, D24A, D25, D25A = "0001000004-25-000010", "0001000004-25-000044", "0001000004-26-000010", "0001000004-26-000020"
S24, S25 = ("2024-01-01", "2024-12-28"), ("2024-12-29", "2025-12-27")
DELT_FACTS = company_facts(DELT, "DELT COMPUTE INC (FIXTURE)", {
    "Revenues": {"USD": [
        fact(*S24, 800, D24, "2025-02-05", 2024),
        fact(*S25, 1000, D25, "2026-02-04", 2025),                 # original
        fact(*S25, 1000, D25A, "2026-02-10", 2025, form="10-K/A"),  # amendment repeats the same value
    ]},
})

TICKERS = {str(i): {"cik_str": cik, "ticker": t, "title": n} for i, (cik, t, n) in enumerate([
    (ACME, "ACME", "ACME SEMICONDUCTOR CORP (FIXTURE)"), (BETA, "BETA", "BETA SOFTWARE INC (FIXTURE)"),
    (GAMA, "GAMA", "GAMA DEVICES LTD (FIXTURE)"), (DELT, "DELT", "DELT COMPUTE INC (FIXTURE)")])}


# ---- 10-K HTML ---------------------------------------------------------------------
def _para(topic: str, n: int = 6) -> str:
    sentences = [f"{topic} sentence number {i} explains operating details in plain language for readers of the annual report." for i in range(n)]
    return " ".join(sentences)


def tenk_html(ticker: str, rd_reason: str, risk_sentence: str, include_7a: bool = True) -> str:
    toc = "".join(f"<tr><td>Item {k}.</td><td>{t}</td><td>{i + 3}</td></tr>" for i, (k, t) in enumerate(
        [("1", "Business"), ("1A", "Risk Factors"), ("1B", "Unresolved Staff Comments"), ("2", "Properties"),
         ("7", "Management's Discussion and Analysis"), ("7A", "Quantitative and Qualitative Disclosures About Market Risk"),
         ("8", "Financial Statements")]))
    sec_7a = (f"<p><b>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</b></p><p>{_para('Interest rate and currency exposure')}</p>"
              if include_7a else "")
    return f"""<html><head><title>{ticker} 10-K</title><style>.x{{color:red}}</style></head><body>
<ix:header><ix:hidden>HIDDEN_JUNK_TOKEN</ix:hidden></ix:header>
<p>{ticker} ANNUAL REPORT ON FORM 10-K</p>
<table>{toc}</table>
<p><b>Item 1. Business</b></p><p>{_para(ticker + ' designs and sells products')}</p>
<p><b>Item 1A. Risk Factors</b></p><p>{risk_sentence} {_para('Supply chain concentration risk')}</p>
<p>For discussion of results see Item 7. Management's Discussion and Analysis later in this report.</p>
<p><b>Item 1B.</b> Unresolved Staff Comments</p><p>None.</p>
<p><b>Item 2. Properties</b></p><p>{_para('Our facilities')}</p>
<p><b>Item 7.</b> <b>Management's Discussion and Analysis</b></p>
<p>Research and development expense changed because {rd_reason}. {_para('Results of operations discussion')}</p>
<table><tr><td>Revenue</td><td>130,000</td></tr></table>
{sec_7a}
<p><b>Item 8. Financial Statements</b></p><p>Statements follow.</p></body></html>"""


def submissions(cik: int, filings: list[tuple]) -> dict:
    """filings: (accession, filingDate, reportDate, primaryDocument[, form]) annual reports; form defaults to 10-K.
    An 8-K is appended as noise."""
    rows = [(*f, "10-K")[:5] if len(f) == 4 else f for f in filings] + [("0000000000-00-000001", "2024-05-01", "", "eightk.htm", "8-K")]
    return {"cik": str(cik), "filings": {"recent": {
        "accessionNumber": [r[0] for r in rows], "filingDate": [r[1] for r in rows], "reportDate": [r[2] for r in rows],
        "form": [r[4] for r in rows], "primaryDocument": [r[3] for r in rows]}}}


ACME_FILINGS = [(A25, F25, "2025-02-02", "acme-20250202.htm"), (A24, F24, "2024-01-28", "acme-20240128.htm"),
                (A23, F23, "2023-01-29", "acme-20230129.htm")]
BETA_FILINGS = [(B25, G25, "2025-06-30", "beta-20250630.htm")]

ACME_HTML = {
    "acme-20250202.htm": tenk_html("ACME", "of higher headcount and AI accelerator engineering compute costs", "Export restrictions could limit our sales."),
    "acme-20240128.htm": tenk_html("ACME", "of new product tape-outs and mask set expenses", "A single foundry supplies most of our wafers."),
    "acme-20230129.htm": tenk_html("ACME", "of continued investment in graphics architecture", "Demand for our products is cyclical.", include_7a=False),
}
BETA_HTML = {"beta-20250630.htm": tenk_html("BETA", "of expanded cloud platform engineering teams", "Cybersecurity incidents could harm customers and reputation.")}


DELT_FILINGS = [
    (D25A, "2026-02-10", "2025-12-27", "delt-20251227-a.htm", "10-K/A"),
    (D25, "2026-02-04", "2025-12-27", "delt-20251227.htm", "10-K"),
    (D24A, "2025-04-20", "2024-12-28", "delt-20241228-a.htm", "10-K/A"),
    (D24, "2025-02-05", "2024-12-28", "delt-20241228.htm", "10-K"),
]
PART3_ONLY = "<html><body><p>EXPLANATORY NOTE</p><p>This Amendment No. 1 only adds Part III information. Part III is incorporated by reference.</p></body></html>"
DELT_HTML = {
    "delt-20251227.htm": tenk_html("DELT", "of higher engineering headcount; ASP increased 15 percent and unit shipments increased 31 percent", "Export limits."),
    "delt-20251227-a.htm": tenk_html("DELT", "of higher engineering headcount; unit shipments increased 15 percent and ASP increased 31 percent", "Export limits."),
    "delt-20241228.htm": tenk_html("DELT", "of platform investment in the prior year", "Supplier concentration."),
    "delt-20241228-a.htm": PART3_ONLY,
}


class FakeSEC:
    """httpx transport serving the synthetic data; records every request."""

    def __init__(self, extra_status: dict[str, list[int]] | None = None):
        self.requests: list[httpx.Request] = []
        self.extra_status = extra_status or {}
        self.routes: dict[str, bytes] = {
            "https://www.sec.gov/files/company_tickers.json": json.dumps(TICKERS).encode(),
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{ACME:010d}.json": json.dumps(ACME_FACTS).encode(),
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{BETA:010d}.json": json.dumps(BETA_FACTS).encode(),
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{GAMA:010d}.json": json.dumps(GAMA_FACTS).encode(),
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{DELT:010d}.json": json.dumps(DELT_FACTS).encode(),
            f"https://data.sec.gov/submissions/CIK{DELT:010d}.json": json.dumps(submissions(DELT, DELT_FILINGS)).encode(),
            f"https://data.sec.gov/submissions/CIK{ACME:010d}.json": json.dumps(submissions(ACME, ACME_FILINGS)).encode(),
            f"https://data.sec.gov/submissions/CIK{BETA:010d}.json": json.dumps(submissions(BETA, BETA_FILINGS)).encode(),
        }
        for cik, filings, pages in ((ACME, ACME_FILINGS, ACME_HTML), (BETA, BETA_FILINGS, BETA_HTML), (DELT, DELT_FILINGS, DELT_HTML)):
            for acc, _f, _r, doc, *_ in filings:
                self.routes[f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"] = pages[doc].encode()

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        queue = self.extra_status.get(url)
        if queue:
            code = queue.pop(0)
            return httpx.Response(code, headers={"Retry-After": "3"} if code == 429 else {}, content=b"")
        if url in self.routes:
            return httpx.Response(200, content=self.routes[url])
        return httpx.Response(404, content=b"not found")

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)
