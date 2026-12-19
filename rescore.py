import json
import re
from pathlib import Path

from datascout.finance_eval import question_checks
from datascout.verified import load_verified


def normalize_answer(text):
    text = text.translate(str.maketrans({
        "\u2011": "-",
        "\u2010": "-",
        "\u202f": " ",
        "\u00a0": " ",
    }))

    text = re.sub(
        r"(\$\s*[\d,]+(?:\.\d+)?)\s*[bB]\b",
        r"\1 billion",
        text,
    )

    return text


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


questions = {
    row["id"]: row
    for row in load_jsonl("eval/fin_questions.jsonl")
}

verified = load_verified(Path("eval/verified_values.csv"))

results = load_jsonl(
    "eval/runs/20261218-140800_dev.jsonl"
)

before = 0
after = 0

for result in results:
    qid = result["id"]
    question = questions[qid]

    normalized = result["answer"]

    checks = question_checks(
        question,
        verified,
        normalized,
        result["trace"],
    )

    old_pass = result["passed"]
    new_pass = checks["passed"]

    before += int(old_pass)
    after += int(new_pass)

    failures = [
        name
        for name, passed in checks["components"].items()
        if not passed
    ]

    print(f"\n{qid}")
    print(f"  Before: {old_pass}")
    print(f"  After:  {new_pass}")
    print(f"  Remaining failures: {failures}")

    if not old_pass and new_pass:
        print("  FIXED BY NORMALIZATION")

    if old_pass and not new_pass:
        print("  REGRESSION")


total = len(results)

print("\n========== SUMMARY ==========")
print(f"Before: {before}/{total} ({before/total:.1%})")
print(f"After:  {after}/{total} ({after/total:.1%})")
print(f"Net change: {after-before:+d} questions")