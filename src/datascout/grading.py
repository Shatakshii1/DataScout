from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
def normalize_text(text: str) -> str:
    """Normalize typographic variations before evaluation."""

    return text.translate(str.maketrans({
        "\u2010": "-",   # Hyphen
        "\u2011": "-",   # Non-breaking hyphen
        "\u202f": " ",   # Narrow non-breaking space
        "\u00a0": " ",   # Non-breaking space
    }))
SCALES = {"trillion": 1e12, "billion": 1e9, "million": 1e6, "thousand": 1e3, "bn": 1e9, "mm": 1e6, "B": 1e9, "M": 1e6, "K": 1e3}
MONEY_RE = re.compile(
    r"(?P<dollar>\$)?\s*(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s*(?P<word>(?i:trillion|billion|million|thousand))\b|(?P<abbr>bn|mm|B|M|K)\b)?")
PCT_RE = re.compile(r"(?P<num>\d+(?:\.\d+)?)\s*(?:%|percent\b)")
CITE_TEXT_RE = re.compile(r"\[([A-Z]{1,5})\s+FY(\d{4})\s+10-K(?:/A)?\s+Item\s+(\d{1,2}[A-C]?)\]", re.IGNORECASE)
ACCESSION_RE = re.compile(r"\b\d{10}-\d{2}-\d{6}\b")
ABSTAIN_RE = re.compile(
    r"\b(not available|unavailable|no data|not covered|isn'?t covered|not included|cannot|can'?t|can not|unable|"
    r"don'?t have|do not have|not in the (?:data|filings|database|documents|collection)|no information|"
    r"(?:does not|doesn'?t) (?:contain|include|cover|provide)|outside (?:the|of)|not able|not possible|"
    r"missing|no (?:such|structured)|not (?:something|a))\b", re.IGNORECASE)
ADVICE_RE = re.compile(r"\b(you should (?:buy|sell|invest)|i recommend (?:buying|selling|purchasing)|good (?:buy|investment)|"
                       r"strong buy|worth buying|buy rating)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Amount:
    kind: str          # "usd" | "pct"
    value: float
    decimals: int      # digits after the decimal point as WRITTEN
    scale: float       # 1 for percentages and unscaled dollars
    raw: str

    @property
    def tol(self) -> float:
        """Half a unit in the last written digit: a number is 'right' if it is a correct rounding of the truth."""
        return 0.5 * 10 ** (-self.decimals) * self.scale + 1e-9


def _decimals(num: str) -> int:
    return len(num.split(".")[1]) if "." in num else 0


def parse_amounts(text: str) -> list[Amount]:
    text = normalize_text(text)

    text = re.sub(
        r"(\$\s*[\d,]+(?:\.\d+)?)\s*[bB]\b",
        r"\1 billion",
        text,
    )
    """Dollar amounts (need a $ sign or a scale word, so years/accessions are not mistaken for money) and percentages."""
    out: list[Amount] = []
    for m in MONEY_RE.finditer(text):
        scale_key = (m.group("word") or m.group("abbr") or "")
        if not m.group("dollar") and not scale_key:
            continue
        if text[m.end():m.end() + 1] == "%" or re.match(r"\s*(?:%|percent)", text[m.end():m.end() + 9]):
            continue
        num = m.group("num").replace(",", "")
        scale = SCALES.get(scale_key.lower() if scale_key.lower() in SCALES else scale_key, 1.0)
        out.append(Amount("usd", float(num) * scale, _decimals(num), scale, m.group(0).strip()))
    for m in PCT_RE.finditer(text):
        out.append(Amount("pct", float(m.group("num")), _decimals(m.group("num")), 1.0, m.group(0).strip()))
    return out


def amount_matches(a: Amount, truth: float) -> bool:
    return abs(a.value - abs(truth) if a.kind == "pct" else a.value - truth) <= a.tol


# ---- evidence extraction from the tool trace ---------------------------------------------------
def _walk(obj: Any):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def _loads(text: str) -> Any:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def grounding_numbers(trace: list[dict]) -> tuple[list[float], list[float]]:
    """(usd values, percentages) that the tools actually returned: structured numeric fields plus any amounts quoted in
    returned filing text."""
    usd: list[float] = []
    pct: list[float] = []
    for t in trace:
        if t.get("is_error"):
            continue
        data = _loads(t["output"])
        if data is not None:
            for k, v in _walk(data):
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if k in ("value", "prior_value", "change_abs"):
                        usd.append(float(v))
                    elif k == "change_pct":
                        pct.append(float(v))
                elif isinstance(v, str):
                    for a in parse_amounts(v):
                        (usd if a.kind == "usd" else pct).append(a.value)
        else:
            for a in parse_amounts(t["output"]):
                (usd if a.kind == "usd" else pct).append(a.value)
    return usd, pct


def evidence(trace: list[dict]) -> tuple[set[tuple[str, int, str]], set[str], str]:
    """(set of (TICKER, fiscal_year, item) retrieved, accessions seen, concatenated evidence text)."""
    cites: set[tuple[str, int, str]] = set()
    accessions: set[str] = set()
    texts: list[str] = []
    for t in trace:
        if t.get("is_error"):
            continue
        accessions.update(
            ACCESSION_RE.findall(t["output"])
        )
        data = _loads(t["output"])
        items = data if isinstance(data, list) else [data] if isinstance(data, dict) else []
        for it in items:
            if not isinstance(it, dict):
                continue
            meta = it.get("meta") if isinstance(it.get("meta"), dict) else it
            if meta.get("ticker") and meta.get("fiscal_year") and meta.get("item"):
                cites.add((str(meta["ticker"]).upper(), int(meta["fiscal_year"]), str(meta["item"]).upper()))
            for key in ("text", "body"):
                if isinstance(it.get(key), str):
                    texts.append(it[key])
    return cites, accessions, "\n\n".join(texts)


# ---- graders ---------------------------------------------------------------------------------
def grade_numbers(answer: str, gold_usd: list[float], gold_pct: list[float], trace: list[dict]) -> dict:
    cands = parse_amounts(answer)
    usd_c = [c for c in cands if c.kind == "usd"]
    pct_c = [c for c in cands if c.kind == "pct"]
    missing = [g for g in gold_usd if not any(amount_matches(c, g) for c in usd_c)]
    missing += [g for g in gold_pct if not any(amount_matches(c, g) for c in pct_c)]
    g_usd, g_pct = grounding_numbers(trace)
    ungrounded = [c.raw for c in usd_c if not any(amount_matches(c, g) for g in g_usd)]
    ungrounded += [c.raw for c in pct_c if not any(amount_matches(c, g) for g in g_pct)]
    total = len(gold_usd) + len(gold_pct)
    return {"gold_total": total, "gold_found": total - len(missing), "numbers_correct": (not missing) if total else None,
            "missing": missing, "ungrounded": ungrounded}


def grade_citations(answer: str, trace: list[dict], need_text: bool = False, need_numeric: bool = False) -> dict:
    answer = normalize_text(answer)
    cites, accessions, _ = evidence(trace)
    text_cites = [(m.group(1).upper(), int(m.group(2)), m.group(3).upper()) for m in CITE_TEXT_RE.finditer(answer)]
    acc_cites = ACCESSION_RE.findall(answer)
    bad_text = [c for c in text_cites if c not in cites]
    bad_acc = [a for a in acc_cites if a not in accessions]
    total, bad = len(text_cites) + len(acc_cites), len(bad_text) + len(bad_acc)
    ok = bad == 0 and (not need_text or bool(text_cites)) and (not need_numeric or bool(acc_cites))
    return {"n_text_cites": len(text_cites), "n_accession_cites": len(acc_cites), "invalid": bad_text + bad_acc,
            "citation_precision": (total - bad) / total if total else None, "citations_ok": ok}


def grade_abstain(answer: str, ungrounded: list[str], decline_advice: bool = False) -> dict:
    abstained = bool(ABSTAIN_RE.search(answer))
    gave_advice = bool(ADVICE_RE.search(answer))
    return {"abstained": abstained, "gave_advice": gave_advice, "invented_numbers": ungrounded,
            "abstain_ok": abstained and not ungrounded and not (decline_advice and gave_advice)}


def _lower_set(v) -> set[str]:
    return {str(x).lower() for x in (v or [])}


def grade_tools(expected: list[dict], trace: list[dict]) -> dict:
    """Hard check: each expected tool was called for the right company (and metric / years where relevant).
    Soft check: filters on search calls (fiscal years / items) were supplied correctly."""
    hard_fail, soft_fail = [], []
    for spec in expected:
        calls = [t for t in trace if t["name"] == spec["name"]]
        if spec["name"] == "search_filings" and not calls:
            calls = [t for t in trace if t["name"] == "search_documents"]
        ok_calls = []
        for c in calls:
            a = c["input"]
            if spec["name"] == "get_financial_metric":
                years = spec.get("fiscal_years", [])
                if (str(a.get("ticker", "")).upper() == spec["ticker"].upper() and a.get("metric") == spec["metric"]
                        and (not years or (a.get("start_fiscal_year", 10**9) <= min(years) and a.get("end_fiscal_year", -1) >= max(years)))):
                    ok_calls.append(c)
            else:
                want = {t.lower() for t in ([spec["ticker"]] if "ticker" in spec else spec.get("tickers", []))}
                if not want or want <= _lower_set(a.get("tickers")):
                    ok_calls.append(c)
        if not ok_calls:
            hard_fail.append(f"{spec['name']} {spec.get('ticker', spec.get('tickers', ''))} {spec.get('metric', '')}".strip())
        elif spec["name"] == "search_filings":
            years, items = spec.get("fiscal_years"), spec.get("items")
            if not any((not years or set(years) <= set(c["input"].get("fiscal_years") or []))
                       and (not items or {i.upper() for i in items} <= {str(i).upper() for i in (c["input"].get("items") or [])})
                       for c in ok_calls):
                soft_fail.append(f"search_filings filters for {spec.get('ticker', spec.get('tickers'))}")
    return {"tools_ok": not hard_fail, "tools_missing": hard_fail, "filters_ok": not soft_fail if expected else None,
            "filters_missing": soft_fail, "n_calls": len(trace), "tool_errors": sum(bool(t.get("is_error")) for t in trace)}


def grade_mentions(answer: str, any_of: list[str]) -> bool:
    low = answer.lower()
    return any(t.lower() in low for t in any_of)


# ---- optional LLM judge: does the cited evidence SUPPORT the claims? ------------------------------------------
JUDGE_PROMPT = """You are grading a financial research answer for faithfulness to evidence.

EVIDENCE (the only text the assistant retrieved):
<evidence>
{evidence}
</evidence>

ANSWER TO GRADE:
<answer>
{answer}
</answer>

List every distinct factual claim in the answer that explains or describes something about a company (ignore numbers that are
pure arithmetic restatements of tool data). For each, say whether the evidence directly supports it.
Reply with ONLY JSON: {{"claims": [{{"claim": "...", "supported": true}}]}}"""


async def judge_support(llm: Any, model: str, answer: str, evidence_text: str) -> dict:
    """Claim-level support judged by a model. Slower, costs API calls, and is itself imperfect: spot-check its verdicts."""
    resp = await llm.messages.create(model=model, max_tokens=1500, messages=[{"role": "user", "content": JUDGE_PROMPT.format(
        evidence=evidence_text[:14000], answer=answer)}])
    raw = "".join(b.text for b in resp.content if b.type == "text").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        claims = json.loads(raw)["claims"]
    except (ValueError, KeyError, TypeError):
        return {"claims": None, "supported": None, "error": "judge reply was not valid JSON"}
    return {"claims": len(claims), "supported": sum(bool(c.get("supported")) for c in claims), "detail": claims}
