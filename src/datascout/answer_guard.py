"""Conservative final-pass repairs. No benchmark inputs or model calls."""
import json
import re

from .grading import amount_matches, normalize_text, parse_amounts

_PAREN = re.compile(r"\(([A-Z]{1,5})\s+FY(\d{4})\s+(10[-‑‐]K(?:/A)?)\s+Item\s+(\d{1,2}[A-C]?)\)", re.I)
_METRICS = {
    "rd_expense": r"\b(?:r\s*&\s*d|research[ -]and[ -]development)\b",
    "revenue": r"\brevenues?\b",
    "operating_income": r"\boperating (?:income|loss)\b",
}


def _mentions_company(question, ticker, company):
    names = {ticker, re.split(r"\s+(?:corp(?:oration)?|inc)\b", company, flags=re.I)[0]}
    return any(name and re.search(r"\b" + re.escape(name) + r"\b", question, re.I)
               for name in names)


def _matches(row, amounts):
    for amount in amounts:
        keys = ("change_pct",) if amount.kind == "pct" else ("value", "prior_value", "change_abs")
        if not any(type(row.get(k)) in (float, int) and amount_matches(amount, row[k])
                   for k in keys):
            return False
    return True


def _resolve_pair(question, answer, tools, evidence):
    # Only handle a single-company change followed by a quantified explanation.
    first, marker, rest = answer.partition("【get_financial_metric】")
    explanation, end, tail = rest.partition("【search_filings】")
    if not marker or not end or answer.count("【") != 2:
        return answer
    metrics = [p for name, p in tools if name == "get_financial_metric"]
    if len(metrics) != 1 or not isinstance(metrics[0], dict):
        return answer
    data = metrics[0]
    ticker = data.get("ticker")
    pattern = _METRICS.get(data.get("metric"))
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
    if (not ticker or not pattern or len(years) != 1 or data.get("unit") != "USD"
            or not _mentions_company(question, ticker, data.get("company") or "")
            or not _mentions_company(first, ticker, data.get("company") or "")
            or not re.search(pattern, normalize_text(question), re.I)
            or not re.search(pattern, normalize_text(first), re.I)):
        return answer
    year = years.pop()
    amounts = parse_amounts(first)
    if year not in first or not any(a.kind == "usd" for a in amounts):
        return answer
    rows = [r for r in data.get("rows", []) if isinstance(r, dict)
            and str(r.get("fiscal_year")) == year and _matches(r, amounts)]
    if len(rows) != 1:
        return answer
    accession = (rows[0].get("source") or {}).get("accession")
    if accession not in evidence["financial"]:
        return answer
    claims = parse_amounts(explanation)
    if not claims or any(a.kind != "pct" for a in claims) or parse_amounts(tail):
        return answer
    sources = set()
    for name, hits in tools:
        if name != "search_filings":
            continue
        for hit in hits if isinstance(hits, list) else [hits]:
            if not isinstance(hit, dict):
                continue
            meta = hit.get("meta") or hit
            text = hit.get("text")
            if not isinstance(meta, dict) or not isinstance(text, str):
                continue
            key = (ticker, int(year), meta.get("form"), "7")
            if (meta.get("ticker") != ticker or str(meta.get("fiscal_year")) != year
                    or str(meta.get("item")) != "7" or key not in evidence["filings"]
                    or not re.search(pattern, normalize_text(text), re.I)):
                continue
            percentages = {a.value for a in parse_amounts(text) if a.kind == "pct"}
            if all(c.value in percentages for c in claims):
                sources.add(key)
    if len(sources) != 1:
        return answer
    filing = "[{} FY{} {} Item {}]".format(*sources.pop())
    return f"{first} (SEC XBRL, accession {accession}){explanation} {filing}{tail}"


def _comparison_citations(question, answer, tools, evidence):
    """Resolve per-company revenue bullets by evidence, never by call order."""
    if "【" not in answer or not re.search(r"\brevenue\b", question, re.I):
        return answer
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
    if len(years) != 1:
        return answer
    year = int(years.pop())
    companies = {}
    for name, data in tools:
        if name != "get_financial_metric":
            continue
        if (not isinstance(data, dict) or data.get("metric") != "revenue"
                or data.get("unit") != "USD" or not isinstance(data.get("rows"), list)):
            return answer
        ticker, company = data.get("ticker"), data.get("company")
        if not isinstance(ticker, str) or not isinstance(company, str) or ticker in companies:
            return answer
        if not _mentions_company(question, ticker, company):
            return answer
        rows = [r for r in data["rows"] if isinstance(r, dict)
                and str(r.get("fiscal_year")) == str(year)]
        if len(rows) != 1 or not isinstance(rows[0].get("source"), dict):
            return answer
        row = rows[0]
        source = row["source"].get("accession")
        values = (row.get("prior_value"), row.get("value"), row.get("change_pct"))
        if (not isinstance(source, str) or source not in evidence["financial"]
                or not all(type(v) in (int, float) and v > 0 for v in values)):
            return answer
        companies[ticker] = company, source, values
    if len(companies) < 2:
        return answer

    seen = set()
    parts = []
    for line in answer.splitlines(keepends=True):
        refs = list(re.finditer(r"【[^】\n]*get_financial_metric[^】\n]*】", line, re.I))
        if not refs:
            parts.append(line)
            continue
        if len(refs) != 1:
            return answer
        ref = refs[0]
        claim = normalize_text(line[:ref.start()]).replace("*", "")
        names = [t for t, (company, _, _) in companies.items()
                 if _mentions_company(claim, t, company)]
        if len(names) != 1 or names[0] in seen:
            return answer
        ticker = names[0]
        _, source, (prior, current, change) = companies[ticker]
        dates = [int(y) for y in re.findall(r"(?<![\d$])(?:19|20)\d{2}\b", claim)]
        amounts = parse_amounts(claim)
        dollars = [a for a in amounts if a.kind == "usd"]
        rates = [a for a in amounts if a.kind == "pct"]
        if (dates not in ([], [year], [year - 1, year])
                or len(dollars) > 2 or len(rates) != 1
                or not amount_matches(rates[0], change)
                or re.search(r"\b(?:fell|down|decreas\w*|declin\w*|drop\w*)\b|[-−]\s*[$\d]", claim, re.I)
                or re.search(r"[\w$%]", line[ref.end():])):
            return answer
        expected = [prior, current] if len(dollars) == 2 else [current]
        if any(not amount_matches(a, v) for a, v in zip(dollars, expected)):
            return answer
        seen.add(ticker)
        parts.append(line[:ref.start()] + f" (SEC XBRL, accession {source})" + line[ref.end():])
    return "".join(parts) if seen == companies.keys() else answer


def guard_answer(question, answer, trace, evidence):
    tools = []
    for entry in trace:
        if entry.get("is_error"):
            continue
        try:
            tools.append((entry.get("name"), json.loads(entry["output"])))
        except (KeyError, ValueError, TypeError):
            return answer, None

    if tools and all(name == "list_financial_coverage" for name, _ in tools):
        if any(a.kind == "usd" for a in parse_amounts(answer)):
            annual = any(isinstance(p, dict) and isinstance(p.get("notes"), list)
                         and any(re.match(r"All (financial )?values are annual\b", str(n), re.I)
                                 for n in p["notes"]) for _, p in tools)
            if annual and re.search(r"\b(?:quarter(?:ly)?|Q[1-4])\b", question, re.I):
                return ("The annual financial metrics database does not provide quarterly "
                        "figures. I cannot verify the requested amount from the coverage list.",
                        "quarterly_unavailable")
            return ("The coverage list shows availability only. I cannot verify a dollar "
                    "amount from it.", "coverage_only")

    def canonical(match):
        key = (match[1].upper(), int(match[2]),
               normalize_text(match[3]).upper(), match[4].upper())
        if key in evidence["filings"]:
            return "[{} FY{} {} Item {}]".format(*key)
        return match.group(0)

    fixed = _PAREN.sub(canonical, answer)
    fixed = _comparison_citations(question, fixed, tools, evidence)
    fixed = _resolve_pair(question, fixed, tools, evidence)
    return fixed, "citation_format" if fixed != answer else None
