"""Agent-level evaluation for the financial assistant: tool choice, numeric accuracy, grounding, citations, abstention.

Gold numbers are NOT typed into the questions. Questions reference verified values (eval/verified_values.csv) by
company/metric/year, so there is one place where ground truth lives and every gold number traces to a source URL.
"""
from __future__ import annotations

import time
from typing import Any

from .evaluate import per_question, resolve_rows
from .grading import (evidence, grade_abstain, grade_citations, grade_mentions, grade_numbers, grade_tools, judge_support)
from .stats import bootstrap_ci, fmt_ci, paired_bootstrap_diff
from .verified import VerifiedValue

ENTITY_NAMES = {"NVDA": ("nvidia", "nvda"), "AMD": ("amd", "advanced micro devices"), "MSFT": ("microsoft", "msft")}


def _v(verified: dict, ticker: str, metric: str, fy: int) -> VerifiedValue:
    try:
        return verified[(ticker.upper(), metric, int(fy))]
    except KeyError:
        raise KeyError(f"gold references {ticker} {metric} FY{fy}, which is not in verified_values.csv") from None


def _pct(verified: dict, ticker: str, metric: str, fy: int) -> float:
    cur, prev = _v(verified, ticker, metric, fy), _v(verified, ticker, metric, fy - 1)
    return (cur.value_usd - prev.value_usd) / abs(prev.value_usd) * 100


def resolve_gold(expected: dict, verified: dict) -> tuple[list[float], list[float], str | None]:
    usd, pct, entity = [], [], None
    for n in expected.get("numbers", []):
        if n["kind"] == "value":
            usd.append(float(_v(verified, n["ticker"], n["metric"], n["fiscal_year"]).value_usd))
        elif n["kind"] == "pct_change":
            pct.append(_pct(verified, n["ticker"], n["metric"], n["fiscal_year"]))
        else:
            raise ValueError(f"unknown gold number kind {n['kind']}")
    e = expected.get("entity")
    if e:
        score = (lambda t: _v(verified, t, e["metric"], e["fiscal_year"]).value_usd) if e["kind"] == "max" \
            else (lambda t: _pct(verified, t, e["metric"], e["fiscal_year"]))
        entity = max(e["tickers"], key=score)
    return usd, pct, entity


def question_checks(row: dict, verified: dict, answer: str, trace: list[dict]) -> dict:
    exp = row.get("expected", {})
    gold_usd, gold_pct, entity = resolve_gold(exp, verified)
    nums = grade_numbers(answer, gold_usd, gold_pct, trace)
    cites = grade_citations(answer, trace, exp.get("text_citation", False), exp.get("numeric_citation", False))
    tools = grade_tools(exp["tools"], trace) if exp.get("tools") else None
    comp: dict[str, bool] = {}
    if tools:
        comp["tools"] = tools["tools_ok"]
    if nums["gold_total"]:
        comp["numbers"] = bool(nums["numbers_correct"])
    comp["grounded"] = not nums["ungrounded"]                      # no amount in the answer that the tools did not return
    if entity:
        comp["entity"] = any(n in answer.lower() for n in ENTITY_NAMES.get(entity, (entity.lower(),)))
    if exp.get("must_mention_any"):
        comp["mentions"] = grade_mentions(answer, exp["must_mention_any"])
    comp["citations"] = cites["citations_ok"]
    abst = None
    if exp.get("abstain"):
        abst = grade_abstain(answer, nums["ungrounded"], exp.get("decline_advice", False))
        comp["abstain"] = abst["abstain_ok"]
    return {"components": comp, "passed": all(comp.values()), "tools": tools, "numbers": nums, "citations": cites,
            "abstain": abst, "gold_entity": entity}


async def run_agent_eval(
    rows: list[dict],
    verified: dict,
    session: Any,
    judge: tuple[Any, str] | None = None,
    *,
    initial_results: list[dict] | None = None,
    on_question_complete=None,
) -> list[dict]:

    from .providers import GenerationFailure

    out = list(initial_results or [])
    completed = len(out)

    if completed:
        print(
            f"Restored {completed}/{len(rows)} questions "
            "from checkpoint.",
            flush=True,
        )

    for index, row in enumerate(
        rows[completed:],
        start=completed + 1,
    ):

        print(
            f"Evaluating question {index}/{len(rows)}",
            flush=True,
        )

        session.reset()

        started = time.perf_counter()
        try:
            res = await session.ask(row["question"])
        except GenerationFailure as exc:
            # No fabricated answer, abstention credit, component scores or judge.
            # Only the failed provider call's reported usage is available here.
            out.append({
                "id": row["id"], "category": row["category"],
                "split": row["split"], "question": row["question"],
                "status": "provider_failure", "provider_error": exc.reason,
                "passed": False, "components": {}, "answer": "", "trace": [],
                "steps": None, "usage_complete": False,
                "tokens_in": exc.input_tokens, "tokens_out": exc.output_tokens,
                "latency_s": round(time.perf_counter() - started, 3),
                "original_answer": None, "citation_validation": {},
                "correction_attempted": False, "correction_succeeded": False,
                "correction_input_tokens": 0, "correction_output_tokens": 0,
                "correction_latency_s": 0.0,
            })
            if on_question_complete is not None:
                on_question_complete(out)
            continue

        rec = {
            "id": row["id"],
            "category": row["category"],
            "split": row["split"],
            "question": row["question"],
            "answer": res.answer,
            "status": res.status,
            "steps": res.steps,
            "tokens_in": res.input_tokens,
            "tokens_out": res.output_tokens,
            "latency_s": round(res.latency_s, 2),
            "trace": res.trace,
            "citation_validation": getattr(
                res, "citation_validation", {}
            ),
            "correction_attempted": getattr(
                res, "correction_attempted", False
            ),
            "correction_succeeded": getattr(
                res, "correction_succeeded", False
            ),
            "correction_input_tokens": getattr(
                res, "correction_input_tokens", 0
            ),
            "correction_output_tokens": getattr(
                res, "correction_output_tokens", 0
            ),
            "correction_latency_s": getattr(
                res, "correction_latency_s", 0.0
            ),
            "original_answer": getattr(
                res, "original_answer", None
            ),
            **question_checks(
                row,
                verified,
                res.answer,
                res.trace,
            ),
        }

        if judge and row.get(
            "expected", {}
        ).get("text_citation"):

            rec["judge"] = await judge_support(
                judge[0],
                judge[1],
                res.answer,
                evidence(res.trace)[2],
            )

        out.append(rec)

        if on_question_complete is not None:
            on_question_complete(out)

    return out


def summarize(results: list[dict]) -> dict:
    cats: dict[str, list[float]] = {}
    for r in results:
        cats.setdefault(r["category"], []).append(float(r["passed"]))
    comp: dict[str, list[float]] = {}
    for r in results:
        for k, v in r["components"].items():
            comp.setdefault(k, []).append(float(v))
    n = len(results)
    completed = [r for r in results if r.get("status") != "provider_failure"]
    count = len(completed)
    success = sum(bool(r["passed"]) for r in completed)
    judged = [r["judge"] for r in results if r.get("judge") and r["judge"].get("claims")]
    return {
        "n": n,
        "provider_failures": n - count,
        "completed": count,
        "completion_rate": count / n if n else None,
        "conditional_pass_rate": success / count if count else None,
        "overall": bootstrap_ci([float(r["passed"]) for r in results]),
        "by_category": {c: (len(v), bootstrap_ci(v)) for c, v in sorted(cats.items())},
        "components": {k: (len(v), bootstrap_ci(v)) for k, v in sorted(comp.items())},
        "mean_tool_calls": sum(len(r["trace"]) for r in results) / n if n else 0,
        "mean_tokens": sum(r["tokens_in"] + r["tokens_out"] for r in results) / n if n else 0,
        "mean_latency_s": sum(r["latency_s"] for r in results) / n if n else 0,
        "judge_claims": sum(j["claims"] for j in judged) if judged else None,
        "judge_supported": sum(j["supported"] for j in judged) if judged else None,
    }


def render_summary(s: dict, title: str) -> str:
    lines = [f"{title}: {s['n']} questions", f"  strict pass rate : {fmt_ci(s['overall'])}   (95% bootstrap CI)", "  by category:"]
    conditional = s["conditional_pass_rate"]
    completion = s["completion_rate"]
    lines[2:2] = [
        f"  provider failures: {s['provider_failures']}",
        "  completion rate: " + (f"{completion:.2%}" if completion is not None else "N/A"),
        "  pass among completed: " + (f"{conditional:.2%}" if conditional is not None else "N/A"),
    ]
    if s["provider_failures"]:
        lines.insert(5, "  Component checks exclude provider failures. Token and tool counts are partial.")
    lines += [f"    {c:<13} n={n:<3} {fmt_ci(ci)}" for c, (n, ci) in s["by_category"].items()]
    lines.append("  by component (n = questions where it applies):")
    lines += [f"    {k:<10} n={n:<3} {fmt_ci(ci)}" for k, (n, ci) in s["components"].items()]
    lines.append(f"  efficiency       : {s['mean_tool_calls']:.1f} tool calls, {s['mean_tokens']:.0f} tokens, {s['mean_latency_s']:.1f}s per question")
    if s["judge_claims"]:
        lines.append(f"  judged support   : {s['judge_supported']}/{s['judge_claims']} claims supported by retrieved evidence (LLM judge: spot-check it)")
    return "\n".join(lines)


def render_failures(results: list[dict]) -> str:
    lines = []
    for r in results:
        if r["passed"]:
            continue
        if r.get("status") == "provider_failure":
            lines.append(f"- {r['id']} [{r['category']}] provider_failure ({r['provider_error']})")
            continue
        failed = [k for k, v in r["components"].items() if not v]
        lines.append(f"- {r['id']} [{r['category']}] failed: {', '.join(failed)}")
        if r["tools"] and r["tools"]["tools_missing"]:
            lines.append(f"    tools missing: {r['tools']['tools_missing']}")
        if r["numbers"]["missing"] or r["numbers"]["ungrounded"]:
            lines.append(f"    numbers: missing={r['numbers']['missing']} ungrounded={r['numbers']['ungrounded']}")
        if r["citations"]["invalid"]:
            lines.append(f"    invalid citations: {r['citations']['invalid']}")
        lines.append(f"    answer: {r['answer'][:240].replace(chr(10), ' ')}")
    return "\n".join(lines) or "(no failures)"


def retrieval_summary(retriever: Any, rows: list[dict]) -> str:
    """Retrieval metrics with confidence intervals + paired comparisons between methods."""
    usable = resolve_rows(retriever, rows)
    if not usable:
        return "Retrieval eval: no questions with relevant_meta/relevant_docs matched an ingested document."
    pq = per_question(retriever, usable)
    lines = [f"Retrieval eval: {len(usable)} questions with text gold (document-level relevance)",
             "  mode      recall@1          recall@3          recall@5          MRR"]
    for mode, rs in pq.items():
        cells = [fmt_ci(bootstrap_ci([r[k] for r in rs])) for k in ("hit@1", "hit@3", "hit@5")]
        lines.append(f"  {mode:<8}  " + "  ".join(f"{c:<16}" for c in cells) + "  " + fmt_ci(bootstrap_ci([r["rr"] for r in rs]), pct=False))
    for a, b in (("hybrid", "bm25"), ("hybrid", "vector")):
        for key, label in (("hit@3", "recall@3"), ("rr", "MRR")):
            m, lo, hi = paired_bootstrap_diff([r[key] for r in pq[a]], [r[key] for r in pq[b]])
            verdict = "difference is distinguishable from noise" if lo > 0 or hi < 0 else "NOT distinguishable from noise"
            lines.append(f"  {a} - {b} {label}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  -> {verdict}")
    lines.append("  caution: with few documents every method finds the right document; use harder or passage-level labels.")
    return "\n".join(lines)
