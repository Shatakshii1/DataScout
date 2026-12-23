"""Run from the repository root. Default command performs local checks only."""
import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from datascout import experiments, splits
from datascout.finance_eval import resolve_gold
from datascout.verified import load_verified

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
Q, V, LOCK = [HERE / x for x in ("questions.jsonl", "verified_values.csv", "split.lock.json")]
RUNS = ROOT / "eval/runs/v3"
DATA = "0026c6fc48bd597b01522b1b082bb3dd5ce46d4c97a87da4d59cda912dbce7ec"


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check_files():
    for name, expected in json.loads((HERE / "manifest.json").read_text()).items():
        data = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(data).hexdigest() == expected, f"Changed benchmark file {name}")
    rows = splits.load_questions(Q)
    require(Counter(r["category"] for r in rows) ==
            dict(sql=10, text=8, combined=6, unanswerable=6), "Wrong category counts")
    previous = splits.load_questions(ROOT / "eval/fin_questions.jsonl")
    texts = {r["question"].casefold() for r in rows}
    require(len(texts) == 30 and not texts.intersection(r["question"].casefold() for r in previous),
            "Duplicate question")
    require(all(r["split"] == "test" for r in rows), "Unexpected split")
    refs = load_verified(V)
    require(len(refs) == 27, "Reference count mismatch")
    for r in rows:
        resolve_gold(r["expected"], refs)
    print("30 test questions, 27 reference records. All numeric keys resolve.")
    return rows, refs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "freeze", "final"], nargs="?", default="check")
    action = parser.parse_args().action
    rows, refs = check_files()
    from datascout.config import get_settings
    from datascout.dataset_fingerprint import dataset_fingerprint
    import sqlite3
    os.chdir(ROOT)
    settings = get_settings()
    path = Path(settings.db_path).resolve()
    require(path.is_file(), f"Database missing: {path}")
    require(dataset_fingerprint(path)["sha256"] == DATA, "Select the original phase F dataset.")
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        for (ticker, metric, fy), v in refs.items():
            data = db.execute("SELECT period_end,value FROM financial_metrics JOIN companies USING(cik) "
                              "WHERE ticker=? AND metric=? AND fiscal_year=?", (ticker, metric, fy)).fetchall()
            require(data == [(v.period_end, v.value_usd)], f"Reference mismatch {ticker} {metric} {fy}")
        for row in rows:
            m = row.get("relevant_meta")
            if m:
                doc = f"{m['ticker']}/FY2025/10-K_item-{m['item']}.md"
                chunks = db.execute("SELECT text FROM chunks WHERE doc_id=?", (doc,)).fetchall()
                body = " ".join(str(c[0]) for c in chunks).casefold()
                require(any(t.casefold() in body for t in row["expected"]["must_mention_any"]),
                        f"Check indexed source for {row['id']}")
    print("Database fingerprint, amounts, dates and filing keyword checks passed.")
    if action == "freeze":
        splits.freeze(rows, LOCK)
    lock = splits.load_lock(LOCK)
    if lock:
        splits.check_integrity(rows, lock)
        require(len(lock["test_hashes"]) == 30, "Incomplete lock")
        print("Verified 30 locked questions.")
    if action != "final":
        print("No model requests sent.")
        return
    require(lock, "Freeze first.")
    require(settings.provider == "groq" and settings.model == "openai/gpt-oss-20b",
            "Expected Groq GPT-OSS-20B")
    require(os.environ.get("GROQ_API_KEY", "").strip(), "Missing Groq key")
    require(not (RUNS / "test_runs.jsonl").exists() and not list(RUNS.glob("*.metadata.json")),
            "Prior attempt exists. Preserve its metadata and review before proceeding.")
    from datascout.cli import main as cli
    RUNS.mkdir(parents=True, exist_ok=True)
    experiments.BENCHMARK_VERSION = "3.0"
    cli(["fin", "eval", "--questions", str(Q), "--verified", str(V), "--lock", str(LOCK),
         "--split", "test", "--final", "--skip-retrieval", "--runs-dir", str(RUNS),
         "--test-log", str(RUNS / "test_runs.jsonl")])


if __name__ == "__main__":
    main()
