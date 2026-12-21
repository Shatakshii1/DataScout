"""Replay the three original dev trials locally without invoking the model."""
import json
from pathlib import Path

from datascout.agent import _extract_citation_evidence, validate_citations
from datascout.answer_guard import guard_answer
from datascout.finance_eval import question_checks
from datascout.verified import load_verified

RUNS = ("20261220-223223_dev_3348a658", "20261220-224709_dev_7dc5c750",
        "20261221-032519_dev_f0516ffd")


def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    root = Path(__file__).resolve().parent / "eval"
    questions = {q["id"]: q for q in read_rows(root / "fin_questions.jsonl")
                 if q["split"] == "dev"}
    verified = load_verified(root / "verified_values.csv")
    before = after = total = 0
    for run in RUNS:
        rows = read_rows(root / "runs" / (run + ".jsonl"))
        if len(rows) != len(questions) or {r["id"] for r in rows} != set(questions):
            raise ValueError(f"Missing or duplicate dev questions in {run}")
        for r in rows:
            q = questions[r["id"]]
            if r["split"] != "dev" or r["question"] != q["question"]:
                raise ValueError("Unexpected split or changed question")
            answer, trace = r["answer"], r["trace"]
            old = question_checks(q, verified, answer, trace)["passed"]
            if old != r["passed"]:
                raise ValueError(f"Baseline grade changed for {run} {r['id']}")
            new = old
            if r["status"] in ("ok", "citation_failed"):
                fixed, action = guard_answer(q["question"], answer, trace,
                                             _extract_citation_evidence(trace))
                if action and validate_citations(fixed, trace)["valid"]:
                    new = question_checks(q, verified, fixed, trace)["passed"]
                    print(run, r["id"], action, old, "->", new)
                    print(fixed)
            if not new:
                print(run, r["id"], "still failing", r.get("components"))
                print(answer)
            before += old
            after += new
            total += 1
    print(f"Offline dev replay only: {before}/{total} -> {after}/{total} "
          f"({before/total:.2%} -> {after/total:.2%})")


if __name__ == "__main__":
    main()
