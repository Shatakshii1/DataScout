"""Enforced dev/test split for evaluation questions.

A label in a JSON file is not enforcement. What we do instead:
  * `fin freeze` records a SHA-256 of every test question (text + expected answers) in a lock file.
  * Dev runs refuse to include test rows and verify the lock first (editing, moving, or adding a test question after the
    freeze is an error, so you cannot quietly make the test easier after seeing results).
  * Test runs require --final, require a lock, print AGGREGATES ONLY (no per-question failures to debug against), and are
    appended to a run log together with a fingerprint of the source code. If the fingerprint changed between two test runs,
    you tuned on the test set and the log says so.
This cannot stop a determined cheater (you can read the questions file); it makes honest mistakes loud and tuning visible.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


class SplitError(RuntimeError):
    pass


def row_hash(row: dict) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def load_questions(path: str | Path) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [r.get("id") for r in rows]
    if None in ids or len(set(ids)) != len(ids):
        raise SplitError("every question needs a unique 'id'")
    bad = [r["id"] for r in rows if r.get("split") not in ("dev", "test")]
    if bad:
        raise SplitError(f"questions without split 'dev' or 'test': {bad}")
    return rows


def freeze(rows: list[dict], lock_path: str | Path, force: bool = False) -> dict:
    lock_path = Path(lock_path)
    if lock_path.exists() and not force:
        raise SplitError(f"{lock_path} already exists. Test questions are frozen; use --force only if you accept that any "
                         "earlier test results are now void.")
    test = {r["id"]: row_hash(r) for r in rows if r["split"] == "test"}
    if not test:
        raise SplitError("no test questions to freeze")
    lock = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "test_hashes": test}
    lock_path.write_text(json.dumps(lock, indent=1, sort_keys=True), encoding="utf-8")
    return lock


def load_lock(path: str | Path) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def check_integrity(rows: list[dict], lock: dict) -> None:
    by_id = {r["id"]: r for r in rows}
    problems = []
    for qid, h in lock["test_hashes"].items():
        r = by_id.get(qid)
        if r is None:
            problems.append(f"{qid}: frozen test question was deleted")
        elif r["split"] != "test":
            problems.append(f"{qid}: moved out of the test split after freezing")
        elif row_hash(r) != h:
            problems.append(f"{qid}: edited after freezing")
    for r in rows:
        if r["split"] == "test" and r["id"] not in lock["test_hashes"]:
            problems.append(f"{r['id']}: test question added after freezing")
    if problems:
        raise SplitError("Test split integrity check FAILED:\n  " + "\n  ".join(problems) +
                         "\nRestore the questions, or re-freeze with --force (and treat earlier test results as void).")


def select_rows(rows: list[dict], split: str, lock: dict | None, final: bool = False) -> list[dict]:
    if split not in ("dev", "test"):
        raise SplitError("split must be 'dev' or 'test'")
    if lock is not None:
        check_integrity(rows, lock)
    if split == "test":
        if lock is None:
            raise SplitError("The test split is not frozen. Run `datascout fin freeze` first.")
        if not final:
            raise SplitError("Refusing to run the test split without --final. Tune on dev; run test once, at the end.")
    return [r for r in rows if r["split"] == split]


def config_fingerprint(src_dir: str | Path | None = None) -> str:
    """Hash of the system's source code: if it changes between test runs, the system was modified in between."""
    src = Path(src_dir) if src_dir else Path(__file__).parent
    h = hashlib.sha256()
    for p in sorted(src.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def record_test_run(log_path: str | Path, summary: dict, fingerprint: str) -> tuple[int, bool]:
    """Append to the test-run log. Returns (run number, system_changed_since_previous_test_run)."""
    p = Path(log_path)
    prev = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []
    changed = bool(prev) and prev[-1]["fingerprint"] != fingerprint
    entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run": len(prev) + 1,
             "fingerprint": fingerprint, "summary": summary}
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry["run"], changed
