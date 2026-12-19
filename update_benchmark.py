import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

QUESTIONS = ROOT / "eval" / "fin_questions.jsonl"
BACKUP = ROOT / "eval" / "versions" / "fin_questions_v1.jsonl"
LOCK = ROOT / "eval" / "split.lock.json"

if LOCK.exists():
    raise RuntimeError("Benchmark is already frozen.")

if not BACKUP.exists():
    raise RuntimeError("Original benchmark backup missing.")

if QUESTIONS.read_bytes() != BACKUP.read_bytes():
    raise RuntimeError(
        "Current benchmark differs from the original backup."
    )

rows = [
    json.loads(line)
    for line in QUESTIONS.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

assert len(rows) == 22
assert len({r["id"] for r in rows}) == 22

target_years = {
    "q02": 2024,
    "q04": 2025,
    "q07": 2025,
    "q14": 2025,
    "q15": 2025,
    "q16": 2024,
    "q17": 2024,
}

changed = []

for row in rows:
    qid = row["id"]
    expected = row["expected"]

    if qid in target_years:
        for tool in expected.get("tools", []):
            if tool["name"] == "get_financial_metric":
                tool["fiscal_years"] = [target_years[qid]]

        changed.append(qid)

    # The question requests only percentage change.
    if qid == "q04":
        expected["numbers"] = [
            n for n in expected["numbers"]
            if n["kind"] == "pct_change"
        ]

    # Accept either separate company searches
    # or one search covering both companies.
    if qid == "q17":
        tools = expected["tools"]

        tools = [
            t for t in tools
            if t["name"] != "search_filings"
        ]

        for ticker in ["NVDA", "AMD"]:
            tools.append({
                "name": "search_filings",
                "tickers": [ticker],
                "fiscal_years": [2024],
                "items": ["7"],
            })

        expected["tools"] = tools

    # Replace an incorrectly labeled unavailable question.
    if qid == "q21":
        row["question"] = (
            "What was Microsoft's R&D expense for the "
            "first quarter of fiscal 2015, using only "
            "the annual financial metrics database?"
        )

        expected["abstain"] = True
        changed.append(qid)

assert sum(r["split"] == "dev" for r in rows) == 14
assert sum(r["split"] == "test" for r in rows) == 8

assert set(changed) == {
    "q02", "q04", "q07", "q14",
    "q15", "q16", "q17", "q21"
}

output = "".join(
    json.dumps(row, ensure_ascii=False) + "\n"
    for row in rows
)

temporary = QUESTIONS.with_suffix(".tmp")
temporary.write_text(output, encoding="utf-8")
temporary.replace(QUESTIONS)

print("Benchmark updated successfully.")
print("Updated questions:", changed)
print("Total questions:", len(rows))
print("Development questions: 14")
print("Held-out questions: 8")
print("Original benchmark preserved.")