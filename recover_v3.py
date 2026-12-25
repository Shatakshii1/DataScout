"""One documented replacement for the interrupted v3 attempt. Check by default."""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from datascout import experiments as exp, splits
from datascout.agent import AgentSession, SYSTEM_PROMPT
from datascout.config import get_settings
from datascout.dataset_fingerprint import dataset_fingerprint
from datascout.finance_eval import run_agent_eval, summarize, render_summary
from datascout.verified import load_verified

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "eval/v3"
RUNS = ROOT / "eval/runs/v3"
OLD = "20261224-234115_test_e2182417"
OUT = RUNS / "recovery"
STATE = OUT / "private-progress.json"
LOG = RUNS / "test_runs.jsonl"


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(state):
    tmp = STATE.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(state, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(STATE)


def compact(r):
    # No answers, prompts, tool arguments, evidence or original answers on disk.
    return {**{k: r[k] for k in ("id", "category", "status", "passed", "components",
                                 "tokens_in", "tokens_out", "latency_s")},
            "trace": [None] * len(r["trace"])}


async def evaluate(rows, refs, state):
    def checkpoint(done):
        state["records"] = [compact(r) for r in done]
        save(state)

    if len(state["records"]) < len(rows):
        async with AgentSession() as session:
            await run_agent_eval(rows, refs, session, None,
                                 initial_results=state["records"],
                                 on_question_complete=checkpoint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "start", "resume"], nargs="?", default="check")
    action = parser.parse_args().action
    os.chdir(ROOT)
    old_path = RUNS / (OLD + ".metadata.json")
    old = read(old_path)
    require(old["run_id"] == OLD and old["status"] == "failed"
            and old.get("error_type") == "BadRequestError" and not old.get("results"),
            "Unexpected prior run. Stop for review.")
    require(not LOG.exists() and set(RUNS.glob("*.metadata.json")) == {old_path},
            "Another test attempt or result exists. Stop for review.")
    q, v, lock = [BASE / x for x in ("questions.jsonl", "verified_values.csv", "split.lock.json")]
    subprocess.run([sys.executable, str(BASE / "benchmark.py"), "check"], check=True)
    rows = splits.select_rows(splits.load_questions(q), "test", splits.load_lock(lock), final=True)
    require(len(rows) == 30, "Expected 30 frozen questions.")
    refs = load_verified(v)
    cfg = get_settings()
    exp.BENCHMARK_VERSION = "3.0"
    meta = exp.create_metadata(provider=cfg.provider, model=cfg.model, prompt=SYSTEM_PROMPT,
                               questions_path=q, verified_path=v, split="test", question_count=len(rows))
    meta["benchmark"]["dataset"] = dataset_fingerprint(cfg.db_path)
    meta["code"]["source_fingerprint"] = splits.config_fingerprint()
    meta["judge_enabled"] = False
    require(meta["benchmark"] == old["benchmark"] and meta["model"] == old["model"]
            and meta["code"]["prompt_sha256"] == old["code"]["prompt_sha256"]
            and old["judge_enabled"] is False, "Prior benchmark, dataset, prompt or model mismatch.")
    fixed = dict(source=meta["code"]["source_fingerprint"], commit=meta["code"]["git_commit"],
                 steps=cfg.max_agent_steps, lock=exp.file_hash(lock), runner=exp.file_hash(Path(__file__)),
                 launcher=exp.file_hash(BASE / "benchmark.py"), prior=exp.file_hash(old_path))
    state = read(STATE) if STATE.exists() else None
    if state is not None:
        require(state["fixed"] == fixed, "Recovery configuration changed.")
        records = state["records"]
        require(len(records) <= len(rows) and all(
            r["id"] == qrow["id"] and r["category"] == qrow["category"] and type(r["passed"]) is bool
            for r, qrow in zip(records, rows)), "Invalid checkpoint order or scores.")
        meta = state["metadata"]
        require(meta["status"] != "completed", "Recovery already completed.")
    print("Completed questions saved:", len(state["records"]) if state else 0)
    if action == "check":
        print("Preflight passed. No model calls.")
        return
    require(os.getenv("GROQ_API_KEY", "").strip(), "Missing Groq API key.")
    if action == "start":
        require(state is None and not OUT.exists(), "Recovery exists. Use resume if interrupted.")
        OUT.mkdir()
        meta.update(prior_failed_run=OLD, attempt=2, duration_seconds=0,
                    recovery_note="Prior attempt stopped during question 18. Provider handling changed.",
                    interruptions=[])
        state = dict(fixed=fixed, metadata=meta, records=[])
    else:
        require(state is not None, "No saved recovery found.")
    meta["status"] = "running"
    save(state)
    exp.save_metadata(meta, OUT)
    started = time.monotonic()
    try:
        asyncio.run(evaluate(rows, refs, state))
    except (Exception, KeyboardInterrupt) as exc:
        meta["status"] = "interrupted"
        meta["interruptions"].append(dict(error=type(exc).__name__, saved=len(state["records"])))
        print("Stopped:", type(exc).__name__, "Saved:", len(state["records"]), "of 30")
        raise SystemExit(1) from None
    finally:
        meta["duration_seconds"] += round(time.monotonic() - started, 3)
        save(state)
        exp.save_metadata(meta, OUT)
    records = state["records"]
    require(len(records) == 30, "Incomplete evaluation.")
    s = summarize(records)
    reliability = {k: s[k] for k in ("provider_failures", "completed", "completion_rate",
                                      "conditional_pass_rate")}
    meta["results"] = dict(questions=30, passed=sum(r["passed"] for r in records),
                           strict_pass_rate=s["overall"][0], confidence_interval=list(s["overall"][1:]),
                           total_input_tokens=sum(r["tokens_in"] for r in records),
                           total_output_tokens=sum(r["tokens_out"] for r in records),
                           total_tool_calls=sum(len(r["trace"]) for r in records),
                           partial_usage_on_failure=bool(s["provider_failures"] or meta["interruptions"]),
                           **reliability)
    meta["status"] = "completed"
    exp.save_metadata(meta, OUT)
    splits.record_test_run(LOG, dict(n=30, overall=s["overall"], run_id=meta["run_id"],
                                     prior_failed_run=OLD, **reliability), fixed["source"])
    save(state)
    print(render_summary(s, "V3 replacement attempt"))
    print("Aggregate metadata:", OUT / (meta["run_id"] + ".metadata.json"))


if __name__ == "__main__":
    main()
