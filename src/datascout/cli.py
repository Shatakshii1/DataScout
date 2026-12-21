"""Command line interface:  datascout <command>"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from .config import get_settings
from .embeddings import get_embedder
from .store import Store


def _need_api_key() -> None:

    provider = get_settings().provider

    key_name = f"{provider.upper()}_API_KEY"

    if not os.getenv(key_name, "").strip():
        sys.exit(
            f"{key_name} is not set. Put it in .env."
        )

def _build():
    s = get_settings()
    store = Store(s.db_path)
    return s, store, get_embedder(s.embed_backend, s.embed_model)


def cmd_ingest(a: argparse.Namespace) -> None:
    from .ingest import ingest, make_contextualizer
    s, store, emb = _build()
    ctx = None
    if a.contextualize:

        if s.provider != "anthropic":
            sys.exit(
                "Contextual ingestion currently requires Anthropic. "
                "Remove --contextualize to continue."
            )

        _need_api_key()
        ctx = make_contextualizer(s.model)
    rep = ingest(store, emb, a.path, prune=a.prune, rebuild=a.rebuild, contextualizer=ctx,
                 max_chars=a.max_chars, overlap=a.overlap, log=lambda m: print(" ", m))
    print(rep.summary())
    for d, err in rep.failed.items():
        print(f"  failed: {d}: {err}")


def cmd_search(a: argparse.Namespace) -> None:
    from .retrieval import Retriever
    _, store, emb = _build()
    filters = {"ticker": a.ticker, "fiscal_year": a.fy, "item": a.item}
    for i, h in enumerate(Retriever(store, emb).search(a.query, k=a.k, mode=a.mode, filters=filters), 1):
        snippet = h.text.replace("\n", " ")[:160]
        print(f"{i}. [{h.doc_id} § {h.section}] score={h.score:.4f} ranks={h.ranks}\n   {snippet}...")


def cmd_eval(a: argparse.Namespace) -> None:
    from .evaluate import evaluate, load_golden, resolve_rows, to_markdown
    from .retrieval import Retriever
    _, store, emb = _build()
    retriever = Retriever(store, emb)
    golden = resolve_rows(retriever, load_golden(a.golden))
    if not golden:
        sys.exit("No evaluable questions (no relevant_docs / relevant_meta matched an ingested document).")
    md = to_markdown(evaluate(retriever, golden), len(golden), emb.name)
    print(md)
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")


def cmd_ask(a: argparse.Namespace) -> None:
    _need_api_key()
    from .agent import AgentSession

    async def run() -> None:
        async with AgentSession() as agent:
            res = await agent.ask(a.question)
            print(res.answer, "\n")
            print(res.footer())
    asyncio.run(run())


def cmd_chat(_a: argparse.Namespace) -> None:
    _need_api_key()
    from .agent import AgentSession

    async def run() -> None:
        async with AgentSession() as agent:
            print("DataScout chat. Commands: /reset  /exit")
            while True:
                try:
                    q = (await asyncio.to_thread(input, "\nyou> ")).strip()
                except EOFError:
                    break
                if not q:
                    continue
                if q in ("/exit", "/quit"):
                    break
                if q == "/reset":
                    agent.reset()
                    print("(conversation cleared)")
                    continue
                res = await agent.ask(q)
                print(f"\n{res.answer}\n\n{res.footer()}")
    asyncio.run(run())


def cmd_serve(_a: argparse.Namespace) -> None:
    from .mcp_server import main as serve
    serve()


def cmd_runs(a: argparse.Namespace) -> None:
    _, store, _ = _build()
    for r in store.recent_runs(a.n):
        print(f"{r['ts']} {r['status']:<9} steps={r['steps']} tools={r['tool_calls']} "
              f"tok={r['input_tokens']}/{r['output_tokens']} {r['latency_s']}s | {r['question'][:70]}")


def cmd_stats(_a: argparse.Namespace) -> None:
    _, store, _ = _build()
    print(store.stats())
    for d in store.list_documents():
        print(f"  {d['doc_id']:<40} {d['n_chunks']:>3} chunks  {d['title']}")


# ---------------- financial pipeline commands ----------------
def _fin_store() -> "FinStore":  # noqa: F821
    from .fin_store import FinStore
    return FinStore(get_settings().db_path)


def _need_sec_agent() -> None:
    if "@" not in os.environ.get("SEC_USER_AGENT", ""):
        sys.exit("Set SEC_USER_AGENT in .env, e.g. SEC_USER_AGENT=\"Jane Doe jane@school.edu\" (SEC requires contact info).")


def cmd_fin_pull(a: argparse.Namespace) -> None:
    from .fin_pipeline import make_client, pull_all
    _need_sec_agent()
    store = _fin_store()
    client = make_client(store, a.cache, min_interval=a.min_interval)
    res = pull_all(client, store, [t.upper() for t in a.tickers])
    if res["failed"]:
        sys.exit(f"{len(res['failed'])} company pull(s) failed; fix and re-run (finished downloads are cached).")


def cmd_fin_filings(a: argparse.Namespace) -> None:
    from .fin_pipeline import make_client
    from .filings import build_section_docs
    _need_sec_agent()
    store = _fin_store()
    client = make_client(store, a.cache, min_interval=a.min_interval)
    for t in a.tickers:
        build_section_docs(client, store, t.upper(), (a.fy_start, a.fy_end), Path(a.out), log=lambda m: print(" ", m))
    print(f"Now index them:  datascout ingest {a.out}")


def cmd_fin_rebuild(a: argparse.Namespace) -> None:
    from .fin_pipeline import rebuild_metrics
    store = _fin_store()
    for t in a.tickers:
        print(f"{t.upper()}: {rebuild_metrics(store, t.upper())} resolved rows")


def cmd_fin_check(a: argparse.Namespace) -> None:
    from .quality import run_checks
    issues = run_checks(_fin_store(), [t.upper() for t in a.tickers], a.fy_start, a.fy_end)
    for i in sorted(issues, key=lambda i: ("error", "warn", "info").index(i.severity)):
        if a.verbose or i.severity != "info":
            print(i)
    errors = sum(i.severity == "error" for i in issues)
    print(f"\n{errors} error(s), {sum(i.severity == 'warn' for i in issues)} warning(s), "
          f"{sum(i.severity == 'info' for i in issues)} info")
    if errors:
        sys.exit(1)


def cmd_fin_show(a: argparse.Namespace) -> None:
    from .fin_config import METRICS
    store = _fin_store()
    for m in ([a.metric] if a.metric else list(METRICS)):
        print(f"{a.ticker.upper()} {m}")
        for r in store.metric_series(a.ticker, m, a.fy_start, a.fy_end):
            pct = f"{r['change_pct']:+.1f}%" if r["change_pct"] is not None else "n/a"
            print(f"  FY{r['fiscal_year']} {r['period_start']}..{r['period_end']}  {r['value']:>18,}  yoy {pct:>8}  "
                  f"{r['source']['accession']}{'  RESTATED' if r['restated'] else ''}")


def cmd_fin_steps(a: argparse.Namespace) -> None:
    for r in _fin_store().recent_steps(a.n):
        print(f"{r['ts']} {r['status']:<6} {r['step']:<11} {r['subject']:<22} {r['detail'][:90]}")


def cmd_fin_validate(a: argparse.Namespace) -> None:
    from .verified import load_verified, validate
    ver = load_verified(a.verified)
    tickers = [t.upper() for t in a.tickers] if a.tickers else None
    results = validate(_fin_store(), ver, tickers)
    for r in results:
        t, m, fy = r.key
        mark = "OK  " if r.ok else "FAIL"
        print(f"{mark} {t:<5} {m:<17} FY{fy}  expected {r.expected:>16,}  actual {('-' if r.actual is None else format(r.actual, ',')):>16}  {r.detail}")
    good = sum(r.ok for r in results)
    soft = sum(1 for r in results if ver[r.key].status == "web_sourced")
    print(f"\n{good}/{len(results)} match the verified values.")
    if soft:
        print(f"{soft} of {len(ver)} ground-truth rows are still 'web_sourced': open the filing, confirm, set status=hand_verified.")
    if good != len(results):
        sys.exit(1)


def cmd_fin_freeze(a: argparse.Namespace) -> None:
    from .splits import SplitError, freeze, load_questions
    try:
        lock = freeze(load_questions(a.questions), a.lock, force=a.force)
    except SplitError as e:
        sys.exit(str(e))
    print(f"Froze {len(lock['test_hashes'])} test questions -> {a.lock}. Commit this file. Do not edit test questions now.")


def cmd_fin_eval(a: argparse.Namespace) -> None:
    settings = get_settings()
    import json
    import time
    from .finance_eval import render_failures, render_summary, retrieval_summary, run_agent_eval, summarize
    from .splits import SplitError, config_fingerprint, load_lock, load_questions, record_test_run, select_rows
    from .verified import load_verified
    try:
        lock = load_lock(a.lock)
        rows = select_rows(load_questions(a.questions), a.split, lock, a.final)
    except SplitError as e:
        sys.exit(str(e))
    if lock is None:
        print("note: test split is not frozen yet. Review the questions, then run `datascout fin freeze`.\n")
    verified = load_verified(a.verified)
    print(f"== split={a.split}: {len(rows)} questions ==\n")

    if not a.skip_retrieval:
        from .retrieval import Retriever
        _, store, emb = _build()
        print(retrieval_summary(Retriever(store, emb), rows), "\n")

    if a.skip_agent:
        return

    key_name = f"{settings.provider.upper()}_API_KEY"

    if not os.getenv(key_name, "").strip():
        print(f"Agent eval skipped: {key_name} not set.")
        return

    print(f"Provider: {settings.provider}")
    print(f"Model: {settings.model}")

    from .agent import AgentSession, SYSTEM_PROMPT
    from .experiments import create_metadata, save_metadata

    metadata = create_metadata(
        provider=settings.provider,
        model=settings.model,
        prompt=SYSTEM_PROMPT,
        questions_path=a.questions,
        verified_path=a.verified,
        split=a.split,
        question_count=len(rows),
        trial=a.trial,
    )

    metadata["code"]["source_fingerprint"] = (
        config_fingerprint()
    )

    metadata["judge_enabled"] = a.judge
    from .dataset_fingerprint import dataset_fingerprint

    print("Computing dataset fingerprint...")

    dataset = dataset_fingerprint(settings.db_path)

    metadata["benchmark"]["dataset"] = dataset

    print(
        f"Dataset fingerprint: "
        f"{dataset['sha256'][:16]}"
    )

    for table, info in dataset["tables"].items():
        print(
            f"  {table}: {info['rows']} rows"
        )
    from .checkpoints import (
        load_checkpoint,
        save_checkpoint,
    )

    initial_results = []
    checkpoint_path = None

    if a.resume is not None and a.split != "dev":
        sys.exit("Resume is restricted to development runs.")

    if a.split == "dev":

        checkpoint_path = Path(a.runs_dir) / (
            metadata["run_id"] + ".checkpoint.json"
        )

        if a.resume is not None:

            try:
                initial_results = load_checkpoint(
                    a.resume,
                    metadata,
                    rows,
                )

            except (ValueError, OSError, KeyError) as exc:
                sys.exit(f"Resume failed: {exc}")

            metadata["resumed_from"] = a.resume.name
            metadata["restored_questions"] = len(initial_results)

        print(f"Checkpoint: {checkpoint_path}")

    def checkpoint_progress(results):

        if checkpoint_path is not None:
            save_checkpoint(
                checkpoint_path,
                metadata,
                results,
            )

    metadata_path = save_metadata(
        metadata,
        a.runs_dir,
    )

    print(f"Run ID: {metadata['run_id']}")
    print(f"Trial: {a.trial}")
    print(f"Git commit: {metadata['code']['git_commit']}")
    print(f"Metadata: {metadata_path}")

    if metadata["code"]["uncommitted_changes"]:
        print("WARNING: Uncommitted code changes detected.")

    async def go():
        judge = None
        async with AgentSession() as agent:
            if a.judge:
                judge = (agent._llm, agent.settings.model)
            return await run_agent_eval(
                rows,
                verified,
                agent,
                judge,
                initial_results=initial_results,
                on_question_complete=(
                    checkpoint_progress
                    if a.split == "dev"
                    else None
                ),
            )
    started = time.perf_counter()

    try:
        results = asyncio.run(go())
        summary = summarize(results)

    except (Exception, KeyboardInterrupt) as exc:
        metadata["status"] = (
            "interrupted"
            if isinstance(exc, KeyboardInterrupt)
            else "failed"
        )

        if (
            checkpoint_path is not None
            and checkpoint_path.exists()
        ):
            metadata["checkpoint"] = checkpoint_path.name

            print(
                f"\nProgress saved to {checkpoint_path}"
            )
        metadata["error_type"] = type(exc).__name__
        metadata["duration_seconds"] = round(
            time.perf_counter() - started, 3
        )

        save_metadata(metadata, a.runs_dir)
        raise

    metadata["status"] = "completed"

    metadata["duration_seconds"] = round(
        time.perf_counter() - started, 3
    )

    reliability = {k: summary[k] for k in (
        "provider_failures", "completed", "completion_rate", "conditional_pass_rate"
    )}
    metadata["results"] = {
        **reliability,
        "partial_usage_on_failure": bool(summary["provider_failures"]),
        "questions": len(results),
        "passed": sum(bool(r["passed"]) for r in results),
        "strict_pass_rate": summary["overall"][0],
        "confidence_interval": list(summary["overall"][1:]),
        "total_input_tokens": sum(
            r["tokens_in"] for r in results
        ),
        "total_output_tokens": sum(
            r["tokens_out"] for r in results
        ),
        "total_tool_calls": sum(
            len(r["trace"]) for r in results
        ),
    }

    save_metadata(metadata, a.runs_dir)

    print(render_summary(summary, "Agent eval"))
    if a.split == "test":
        run_no, changed = record_test_run(a.test_log, {"n": summary["n"], "overall": summary["overall"], **reliability}, config_fingerprint())
        print(f"\nTest split run #{run_no} logged to {a.test_log}. Per-question details are intentionally not shown.")
        if run_no > 1:
            print("WARNING: the test split has been run before." + (" The system CHANGED since the previous test run: that is tuning on the test set; report the first run." if changed else ""))
    else:
        out = Path(a.runs_dir) / (
            metadata["run_id"] + ".jsonl"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(json.dumps(r) for r in results), encoding="utf-8")
        print(f"\nFailures:\n{render_failures(results)}\n\nFull traces: {out}")


def _add_fin_parsers(sub) -> None:
    from .fin_config import DEFAULT_COMPANIES, DEFAULT_FY_RANGE
    fin = sub.add_parser("fin", help="SEC financial data pipeline").add_subparsers(dest="fin_cmd", required=True)
    tick = dict(nargs="+", default=list(DEFAULT_COMPANIES))
    yrs = lambda s: (s.add_argument("--fy-start", type=int, default=DEFAULT_FY_RANGE[0]),
                     s.add_argument("--fy-end", type=int, default=DEFAULT_FY_RANGE[1]))

    s = fin.add_parser("pull", help="download XBRL company facts and build the metrics table")
    s.add_argument("--tickers", **tick)
    s.add_argument("--cache", default="data/raw/edgar")
    s.add_argument("--min-interval", type=float, default=0.5, help="seconds between requests (SEC cap is 10/s)")
    s.set_defaults(fn=cmd_fin_pull)

    s = fin.add_parser("filings", help="download 10-Ks and write Item sections as indexable markdown")
    s.add_argument("--tickers", **tick)
    yrs(s)
    s.add_argument("--out", default="data/filings")
    s.add_argument("--cache", default="data/raw/edgar")
    s.add_argument("--min-interval", type=float, default=0.5)
    s.set_defaults(fn=cmd_fin_filings)

    s = fin.add_parser("rebuild", help="recompute resolved metrics from stored observations (no network)")
    s.add_argument("--tickers", **tick)
    s.set_defaults(fn=cmd_fin_rebuild)

    s = fin.add_parser("check", help="data-quality checks (exit 1 on errors)")
    s.add_argument("--tickers", **tick)
    yrs(s)
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(fn=cmd_fin_check)

    s = fin.add_parser("show", help="print resolved values with year-over-year change")
    s.add_argument("ticker")
    s.add_argument("--metric")
    yrs(s)
    s.set_defaults(fn=cmd_fin_show)

    s = fin.add_parser("validate", help="compare the database to eval/verified_values.csv (exit 1 on any mismatch)")
    s.add_argument("--verified", default="eval/verified_values.csv")
    s.add_argument("--tickers", nargs="+")
    s.set_defaults(fn=cmd_fin_validate)

    s = fin.add_parser("freeze", help="lock the test questions (hash them) so they cannot be edited unnoticed")
    s.add_argument("--questions", default="eval/fin_questions.jsonl")
    s.add_argument("--lock", default="eval/split.lock.json")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_fin_freeze)

    s = fin.add_parser("eval", help="retrieval + agent evaluation on the dev split (test needs --final)")
    s.add_argument("--questions", default="eval/fin_questions.jsonl")
    s.add_argument("--verified", default="eval/verified_values.csv")
    s.add_argument("--lock", default="eval/split.lock.json")
    s.add_argument("--split", choices=["dev", "test"], default="dev")
    s.add_argument("--final", action="store_true", help="required to run the test split")
    s.add_argument("--skip-retrieval", action="store_true")
    s.add_argument("--skip-agent", action="store_true")
    s.add_argument("--judge", action="store_true", help="also LLM-judge whether cited evidence supports claims (extra API calls)")
    s.add_argument("--runs-dir", default="eval/runs")
    s.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume a development evaluation from a checkpoint.",
    )
    s.add_argument(
        "--trial",
        type=int,
        default=1,
        help="Experiment trial number for repeated evaluations.",
    )
    s.add_argument("--test-log", default="eval/test_runs.jsonl")
    s.set_defaults(fn=cmd_fin_eval)

    s = fin.add_parser("steps", help="recent pipeline step log (successes, warnings, failures)")
    s.add_argument("-n", type=int, default=20)
    s.set_defaults(fn=cmd_fin_steps)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="datascout", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="index a file or folder (incremental)")
    s.add_argument("path")
    s.add_argument("--prune", action="store_true", help="remove indexed docs whose files no longer exist")
    s.add_argument("--rebuild", action="store_true", help="wipe and re-embed (needed after changing embedder)")
    s.add_argument("--contextualize", action="store_true", help="Contextual Retrieval via Claude (costs API calls)")
    s.add_argument("--max-chars", type=int, default=900)
    s.add_argument("--overlap", type=int, default=120)
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("search", help="retrieve chunks without the LLM")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    s.add_argument("--ticker")
    s.add_argument("--fy", type=int)
    s.add_argument("--item")
    s.set_defaults(fn=cmd_search)

    s = sub.add_parser("eval", help="compare bm25 / vector / hybrid on a golden set")
    s.add_argument("--golden", default="eval/golden.jsonl")
    s.add_argument("--out", help="write the markdown table here")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("ask", help="one-shot agent question")
    s.add_argument("question")
    s.set_defaults(fn=cmd_ask)

    _add_fin_parsers(sub)
    sub.add_parser("chat", help="interactive agent chat").set_defaults(fn=cmd_chat)
    sub.add_parser("serve", help="run the MCP server over stdio").set_defaults(fn=cmd_serve)
    sub.add_parser("stats", help="show corpus stats").set_defaults(fn=cmd_stats)

    s = sub.add_parser("runs", help="show recent agent runs (tokens, latency, tools)")
    s.add_argument("-n", type=int, default=10)
    s.set_defaults(fn=cmd_runs)

    from .passages import register

    register(sub)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
