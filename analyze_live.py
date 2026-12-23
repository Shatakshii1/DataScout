"""Generate reproducible reports from completed development trials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datascout.experiments import file_hash

from datascout.trial_analysis import (
    N_BOOT,
    SEED,
    category_performance,
    component_performance,
    consistency_analysis,
    efficiency_analysis,
    failure_analysis,
    overall_performance,
    validate_trials,
)


ROOT = Path(__file__).resolve().parent

RUNS_DIR = ROOT / "eval" / "runs"
REPORTS_DIR = ROOT / "reports"

QUESTIONS_PATH = ROOT / "eval" / "fin_questions.jsonl"
VERIFIED_PATH = ROOT / "eval" / "verified_values.csv"


DEFAULT_RUNS = [
    "20261223-223719_dev_a6662cfb",
    "20261223-223917_dev_1057b454",
    "20261223-225401_dev_4ee1fbe7",
]


def read_jsonl(path: Path) -> list[dict]:
    """Read nonempty JSON Lines records."""

    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def experiment_config(metadata: dict) -> dict:
    """Extract fields that must match across experiments."""

    return {
        "provider": metadata["model"]["provider"],
        "model": metadata["model"]["name"],
        "git_commit": metadata["code"]["git_commit"],
        "source_fingerprint": (
            metadata["code"]["source_fingerprint"]
        ),
        "prompt_sha256": metadata["code"]["prompt_sha256"],
        "benchmark_version": metadata["benchmark"]["version"],
        "questions_sha256": (
            metadata["benchmark"]["questions_sha256"]
        ),
        "reference_values_sha256": (
            metadata["benchmark"]["reference_values_sha256"]
        ),
        "dataset_sha256": (
            metadata["benchmark"]["dataset"]["sha256"]
        ),
        "split": metadata["benchmark"]["split"],
        "judge_enabled": metadata["judge_enabled"],
    }


def load_trials(
    run_ids: list[str],
) -> tuple[list[list[dict]], list[dict], dict]:
    """Load completed trials and reject incompatible experiments."""

    if len(run_ids) < 2:
        raise ValueError("At least two runs are required.")

    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Duplicate run IDs supplied.")

    trials = []
    metadata_records = []

    reference_config = None
    trial_numbers = set()

    for run_id in run_ids:
        if Path(run_id).name != run_id:
            raise ValueError("Supply run IDs without paths.")

        metadata_path = (
            RUNS_DIR / f"{run_id}.metadata.json"
        )

        results_path = RUNS_DIR / f"{run_id}.jsonl"

        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        if metadata["run_id"] != run_id:
            raise ValueError("Run ID mismatch.")

        if metadata["status"] != "completed":
            raise ValueError(
                f"Incomplete experiment: {run_id}"
            )

        if metadata["benchmark"]["split"] != "dev":
            raise ValueError(
                "Only development trials are supported."
            )

        trial_number = metadata["trial"]

        if trial_number in trial_numbers:
            raise ValueError(
                f"Duplicate trial number: {trial_number}"
            )

        trial_numbers.add(trial_number)

        config = experiment_config(metadata)

        if reference_config is None:
            reference_config = config
        else:
            for key, value in config.items():
                if reference_config[key] != value:
                    raise ValueError(
                        f"Incompatible experiment field: {key}"
                    )

        rows = read_jsonl(results_path)

        expected_count = metadata["benchmark"][
            "question_count"
        ]

        if len(rows) != expected_count:
            raise ValueError(
                f"Incomplete results for {run_id}."
            )

        recorded = metadata["results"]

        if len(rows) != recorded["questions"]:
            raise ValueError(
                f"Question count mismatch for {run_id}."
            )

        if sum(r["passed"] for r in rows) != recorded["passed"]:
            raise ValueError(
                f"Pass count mismatch for {run_id}."
            )

        if sum(r["tokens_in"] for r in rows) != recorded[
            "total_input_tokens"
        ]:
            raise ValueError(
                f"Input token mismatch for {run_id}."
            )

        if sum(r["tokens_out"] for r in rows) != recorded[
            "total_output_tokens"
        ]:
            raise ValueError(
                f"Output token mismatch for {run_id}."
            )

        if sum(len(r["trace"]) for r in rows) != recorded[
            "total_tool_calls"
        ]:
            raise ValueError(
                f"Tool call mismatch for {run_id}."
            )

        trials.append(rows)
        metadata_records.append(metadata)

        print(
            f"Loaded trial {trial_number}: "
            f"{recorded['passed']}/{len(rows)} passed"
        )

    ordered = sorted(
        zip(metadata_records, trials),
        key=lambda pair: pair[0]["trial"],
    )

    metadata_records = [m for m, _ in ordered]
    trials = [t for _, t in ordered]

    if [m["trial"] for m in metadata_records] != list(
        range(1, len(trials) + 1)
    ):
        raise ValueError(
            "Expected consecutive trials starting at 1."
        )

    validate_trials(trials)

    if reference_config is None:
        raise ValueError("Missing experiment configuration.")

    if file_hash(QUESTIONS_PATH) != reference_config[
        "questions_sha256"
    ]:
        raise ValueError(
            "The benchmark has changed since evaluation."
        )

    if file_hash(VERIFIED_PATH) != reference_config[
        "reference_values_sha256"
    ]:
        raise ValueError(
            "Reference values have changed since evaluation."
        )

    print("Experiment configuration validation passed.")

    return trials, metadata_records, reference_config


def build_report(run_ids: list[str]) -> dict:
    """Calculate all evaluation statistics."""

    trials, metadata, config = load_trials(run_ids)

    development_rows = [
        row
        for row in read_jsonl(QUESTIONS_PATH)
        if row["split"] == "dev"
    ]

    questions = {
        row["id"]: row
        for row in development_rows
    }

    if len(questions) != len(development_rows):
        raise ValueError("Duplicate benchmark question IDs.")

    if set(questions) != {
        row["id"] for row in trials[0]
    }:
        raise ValueError(
            "Trial questions do not match the benchmark."
        )

    for row in trials[0]:
        if questions[row["id"]]["question"] != row["question"]:
            raise ValueError(
                f"Question text mismatch: {row['id']}"
            )

    efficiency = efficiency_analysis(trials)
    rows = [r for trial in trials for r in trial]
    retry = {
        "attempts": sum(bool(r.get("correction_attempted")) for r in rows),
        "accepted": sum(bool(r.get("correction_succeeded")) for r in rows),
        "guards": sum(bool((r.get("citation_validation") or {}).get("guard_action")) for r in rows),
        "tokens": sum(r["correction_input_tokens"] + r["correction_output_tokens"] for r in rows),
        "seconds": sum(r["correction_latency_s"] for r in rows),
    }

    return {
        "configuration": config,
        "methodology": {
            "bootstrap_iterations": N_BOOT,
            "random_seed": SEED,
            "confidence_level": 0.95,
            "resampling_unit": "question",
            "scores": "recorded live responses",
        },
        "runs": [
            {
                "run_id": m["run_id"],
                "trial": m["trial"],
                "timestamp_utc": m["timestamp_utc"],
                "uncommitted_changes": (
                    m["code"]["uncommitted_changes"]
                ),
                "results": m["results"],
                "results_sha256": file_hash(
                    RUNS_DIR / f"{m['run_id']}.jsonl"
                ),
            }
            for m in metadata
        ],
        "overall": overall_performance(trials),
        "categories": category_performance(trials),
        "components": component_performance(trials),
        "consistency": consistency_analysis(trials),
        "efficiency": efficiency,
        "failures": failure_analysis(trials),
        "live_activity": retry,
    }


def pct(value: float | None) -> str:
    """Format a proportion as a percentage."""

    return f"{value:.2%}" if value is not None else "N/A"


def interval(values: dict) -> str:
    """Format a confidence interval."""

    return (
        f"{pct(values['lower'])} to "
        f"{pct(values['upper'])}"
    )


def render_markdown(report: dict) -> str:
    """Produce a GitHub-compatible Markdown report."""

    config = report["configuration"]
    overall = report["overall"]
    rate = overall["strict_pass_rate"]
    consistency = report["consistency"]
    efficiency = report["efficiency"]
    failures = report["failures"]
    retry = report["live_activity"]

    lines = [
        "# DataScout live development evaluation",
        "",
        "## Experiment overview",
        "",
        "| Configuration | Value |",
        "|---|---|",
        f"| Provider | {config['provider']} |",
        f"| Model | `{config['model']}` |",
        f"| Benchmark version | {config['benchmark_version']} |",
        f"| Split | {config['split']} |",
        f"| Trials | {overall['n_trials']} |",
        f"| Distinct questions | {overall['n_questions']} |",
        f"| Evaluated responses | {overall['n_responses']} |",
        f"| Git commit | `{config['git_commit']}` |",
        f"| Source fingerprint | `{config['source_fingerprint']}` |",
        "",
        "## Overall performance",
        "",
        "| Metric | Result |",
        "|---|---:|",
        (
            f"| Strict pass rate | "
            f"**{pct(rate['mean'])}** |"
        ),
        f"| 95% bootstrap CI | {interval(rate)} |",
        (
            f"| Successful responses | "
            f"{overall['total_passed']}/"
            f"{overall['n_responses']} |"
        ),
        (
            f"| Trial standard deviation | "
            f"{overall['trial_standard_deviation'] * 100:.2f} pp |"
        ),
        "",
        "## Individual trials",
        "",
        "| Trial | Passed | Strict pass rate |",
        "|---|---:|---:|",
    ]

    for run in report["runs"]:
        result = run["results"]

        lines.append(
            f"| {run['trial']} | "
            f"{result['passed']}/{result['questions']} | "
            f"{pct(result['strict_pass_rate'])} |"
        )

    for title, key in [
        ("Performance by category", "categories"),
        ("Performance by component", "components"),
    ]:
        lines.extend([
            "",
            f"## {title}",
            "",
            "| Metric | Questions | Pass rate | 95% CI |",
            "|---|---:|---:|---:|",
        ])

        for name, values in report[key].items():
            lines.append(
                f"| {name} | "
                f"{values['n_questions']} | "
                f"{pct(values['mean'])} | "
                f"{interval(values)} |"
            )

    lines.extend([
        "",
        "## Question consistency",
        "",
        "| Classification | Questions |",
        "|---|---:|",
        f"| Always passed | {consistency['always_pass']} |",
        f"| Sometimes passed | {consistency['sometimes_pass']} |",
        f"| Never passed | {consistency['never_pass']} |",
        "",
        "| Question | Category | Passed | Pass rate |",
        "|---|---|---:|---:|",
    ])

    for question_id, row in consistency["questions"].items():
        lines.append(
            f"| {question_id} | "
            f"{row['category']} | "
            f"{row['passed']}/{row['total']} | "
            f"{pct(row['pass_rate'])} |"
        )

    lines.extend([
        "",
        "## Live correction activity",
        "",
        f"- Model retries for citations: {retry['attempts']}",
        f"- Retry answers accepted: {retry['accepted']}",
        f"- Deterministic guard actions: {retry['guards']}",
        f"- Recorded correction tokens: {retry['tokens']:,}",
        f"- Recorded correction latency: {retry['seconds']:.2f} s",
        "",
        "A response can use both mechanisms. These counts do not measure a causal effect on accuracy.",
        "",
        "## Computational efficiency",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Input tokens | {efficiency['input_tokens']:,} |",
        f"| Output tokens | {efficiency['output_tokens']:,} |",
        f"| Total tokens | {efficiency['total_tokens']:,} |",
        f"| Mean tokens per response | {efficiency['mean_tokens']:,.2f} |",
        f"| Total tool calls | {efficiency['total_tool_calls']} |",
        f"| Mean tool calls | {efficiency['mean_tool_calls']:.2f} |",
        f"| Mean latency | {efficiency['mean_latency_s']:.2f} s |",
        f"| Median latency | {efficiency['median_latency_s']:.2f} s |",
        f"| P95 latency | {efficiency['p95_latency_s']:.2f} s |",
        "",
        "## Failure analysis",
        "",
        f"Total failed responses: {failures['total_failures']}",
        "",
        "| Component | Failures |",
        "|---|---:|",
    ])

    for component, count in sorted(
        failures["by_component"].items()
    ):
        lines.append(f"| {component} | {count} |")

    lines.extend([
        "",
        "A response can fail multiple grading components.",
        "",
        "| Trial | Question | Category | Failed checks |",
        "|---|---|---|---|",
    ])

    for row in failures["details"]:
        lines.append(
            f"| {row['trial']} | "
            f"{row['id']} | "
            f"{row['category']} | "
            f"{', '.join(row['failed_components'])} |"
        )

    lines.extend([
        "",
        "## Statistical methodology",
        "",
        f"- {N_BOOT:,} bootstrap resamples with seed {SEED}.",
        "- Repeated trials were averaged within each question.",
        "- Confidence intervals resample distinct questions.",
        "- All runs passed configuration compatibility checks.",
        "",
        "## Limitations",
        "",
        "- The development benchmark was used during iteration.",
        "- The small question set limits generalizability.",
        "- Repeated responses to a question are correlated.",
        "- Perfect observed scores do not establish perfect "
        "performance on unseen questions.",
        "- Citation compliance does not establish semantic "
        "support for every claim.",
        "- Recorded latency includes provider-related delays.",
        "- Token totals cover saved responses and may exclude "
        "interrupted requests.",
        "- Held-out performance is evaluated separately.",
        "",
        "## Reproducibility",
        "",
        "| Trial | Run ID | Uncommitted changes |",
        "|---|---|---|",
    ])

    for run in report["runs"]:
        lines.append(
            f"| {run['trial']} | "
            f"`{run['run_id']}` | "
            f"{run['uncommitted_changes']} |"
        )

    lines.extend([
        "",
        f"- Prompt SHA-256 `{config['prompt_sha256']}`",
        f"- Dataset SHA-256 `{config['dataset_sha256']}`",
        f"- Benchmark SHA-256 `{config['questions_sha256']}`",
        (
            "- Reference values SHA-256 "
            f"`{config['reference_values_sha256']}`"
        ),
        "",
        "Generated by `analyze_live.py`.",
        "",
    ])

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze repeated DataScout development trials."
    )

    parser.add_argument(
        "--runs",
        nargs="+",
        default=DEFAULT_RUNS,
        help="Completed evaluation run IDs in trial order.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPORTS_DIR / "live_1537ba5",
    )

    args = parser.parse_args()

    report = build_report(args.runs)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "trial_analysis.json"
    markdown_path = output_dir / "trial_analysis.md"

    json_text = json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    markdown_text = render_markdown(report)

    json_path.write_text(
        json_text + "\n",
        encoding="utf-8",
    )

    markdown_path.write_text(
        markdown_text,
        encoding="utf-8",
    )

    overall = report["overall"]


    print("\n===== TRIAL ANALYSIS COMPLETE =====")

    print(
        "Strict pass rate:",
        pct(overall["strict_pass_rate"]["mean"]),
    )

    print(
        "95% bootstrap CI:",
        interval(overall["strict_pass_rate"]),
    )

    print("\nReports generated:")
    print(json_path)
    print(markdown_path)


if __name__ == "__main__":
    main()
