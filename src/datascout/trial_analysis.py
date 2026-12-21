"""Statistical analysis of repeated agent evaluation trials."""

from __future__ import annotations

from collections import Counter
from statistics import mean, stdev

import numpy as np

from .stats import bootstrap_ci, paired_bootstrap_diff


N_BOOT = 10_000
SEED = 42


def confidence_interval(values: list[float]) -> dict:
    """Calculate a reproducible 95% bootstrap interval."""

    if not values:
        raise ValueError("Cannot calculate an interval without values.")

    estimate, lower, upper = bootstrap_ci(
        values,
        n_boot=N_BOOT,
        seed=SEED,
    )

    return {
        "mean": estimate,
        "lower": lower,
        "upper": upper,
        "n_questions": len(values),
    }


def validate_trials(trials: list[list[dict]]) -> None:
    """Require complete trials containing the same development questions."""

    if len(trials) < 2:
        raise ValueError("At least two trials are required.")

    if not trials[0]:
        raise ValueError("Trials cannot be empty.")

    expected = {
        row["id"]: (
            row["question"],
            row["category"],
        )
        for row in trials[0]
    }

    for trial_number, trial in enumerate(trials, start=1):
        ids = [row["id"] for row in trial]

        if len(ids) != len(set(ids)):
            raise ValueError(
                f"Duplicate question IDs in trial {trial_number}."
            )

        if any(row["split"] != "dev" for row in trial):
            raise ValueError(
                "Only development trials are supported."
            )

        current = {
            row["id"]: (
                row["question"],
                row["category"],
            )
            for row in trial
        }

        if current != expected:
            raise ValueError(
                f"Question mismatch in trial {trial_number}."
            )

        if any(
            not isinstance(row["passed"], bool)
            for row in trial
        ):
            raise ValueError("Invalid pass result.")


def group_questions(
    trials: list[list[dict]],
) -> dict[str, list[dict]]:
    """Group repeated observations by question ID."""

    validate_trials(trials)

    groups = {}

    for trial in trials:
        for row in trial:
            groups.setdefault(row["id"], []).append(row)

    return dict(sorted(groups.items()))


def overall_performance(
    trials: list[list[dict]],
) -> dict:
    """Average trials within questions before bootstrapping."""

    groups = group_questions(trials)

    question_rates = [
        mean(float(row["passed"]) for row in rows)
        for rows in groups.values()
    ]

    trial_rates = [
        mean(float(row["passed"]) for row in trial)
        for trial in trials
    ]

    return {
        "n_trials": len(trials),
        "n_questions": len(groups),
        "n_responses": sum(len(t) for t in trials),
        "total_passed": sum(
            row["passed"]
            for trial in trials
            for row in trial
        ),
        "trial_pass_rates": trial_rates,
        "trial_standard_deviation": stdev(trial_rates),
        "strict_pass_rate": confidence_interval(
            question_rates
        ),
    }


def category_performance(
    trials: list[list[dict]],
) -> dict:
    """Calculate question-level performance by category."""

    groups = group_questions(trials)

    categories = {}

    for rows in groups.values():
        category = rows[0]["category"]

        rate = mean(
            float(row["passed"])
            for row in rows
        )

        categories.setdefault(category, []).append(rate)

    return {
        category: confidence_interval(values)
        for category, values in sorted(categories.items())
    }


def component_performance(
    trials: list[list[dict]],
) -> dict:
    """Calculate performance for each applicable grading component."""

    groups = group_questions(trials)

    components = {}

    for question_id, rows in groups.items():
        expected = set(rows[0]["components"])

        if any(
            set(row["components"]) != expected
            for row in rows
        ):
            raise ValueError(
                f"Component mismatch for {question_id}."
            )

        for component in expected:
            rate = mean(
                float(row["components"][component])
                for row in rows
            )

            components.setdefault(
                component, []
            ).append(rate)

    return {
        component: confidence_interval(values)
        for component, values in sorted(components.items())
    }


def consistency_analysis(
    trials: list[list[dict]],
) -> dict:
    """Measure how consistently each question passes."""

    groups = group_questions(trials)

    details = {}
    counts = Counter()

    for question_id, rows in groups.items():
        passed = sum(row["passed"] for row in rows)
        total = len(rows)

        if passed == total:
            classification = "always_pass"
        elif passed == 0:
            classification = "never_pass"
        else:
            classification = "sometimes_pass"

        counts[classification] += 1

        details[question_id] = {
            "question": rows[0]["question"],
            "category": rows[0]["category"],
            "passed": passed,
            "total": total,
            "pass_rate": passed / total,
            "classification": classification,
            "trial_results": [
                row["passed"] for row in rows
            ],
        }

    return {
        "always_pass": counts["always_pass"],
        "sometimes_pass": counts["sometimes_pass"],
        "never_pass": counts["never_pass"],
        "consistency_rate": (
            counts["always_pass"] + counts["never_pass"]
        ) / len(groups),
        "questions": details,
    }


def efficiency_analysis(
    trials: list[list[dict]],
) -> dict:
    """Summarize recorded token usage, latency and tool calls."""

    validate_trials(trials)

    rows = [
        row
        for trial in trials
        for row in trial
    ]

    input_tokens = sum(
        row["tokens_in"] for row in rows
    )

    output_tokens = sum(
        row["tokens_out"] for row in rows
    )

    total_tokens = input_tokens + output_tokens

    calls = [
        len(row["trace"]) for row in rows
    ]

    latencies = [
        float(row["latency_s"]) for row in rows
    ]

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "mean_tokens": total_tokens / len(rows),
        "total_tool_calls": sum(calls),
        "mean_tool_calls": mean(calls),
        "mean_latency_s": mean(latencies),
        "median_latency_s": float(
            np.median(latencies)
        ),
        "p95_latency_s": float(
            np.percentile(latencies, 95)
        ),
        "min_latency_s": min(latencies),
        "max_latency_s": max(latencies),
        "total_recorded_latency_s": sum(latencies),
    }


def failure_analysis(
    trials: list[list[dict]],
) -> dict:
    """Identify recurring grading failures."""

    validate_trials(trials)

    component_failures = Counter()
    question_failures = Counter()
    validation_errors = Counter()

    failures = []

    for trial_number, trial in enumerate(trials, start=1):
        for row in trial:
            if row["passed"]:
                continue

            failed_components = [
                name
                for name, passed in row["components"].items()
                if not passed
            ]

            errors = (
                row.get("citation_validation", {})
                .get("final", {})
                .get("errors", [])
            )

            component_failures.update(failed_components)
            question_failures[row["id"]] += 1
            validation_errors.update(errors)

            failures.append({
                "trial": trial_number,
                "id": row["id"],
                "category": row["category"],
                "failed_components": failed_components,
                "validation_errors": errors,
            })

    return {
        "total_failures": len(failures),
        "by_component": dict(component_failures),
        "by_question": dict(question_failures),
        "validation_errors": dict(validation_errors),
        "details": failures,
    }


def correction_analysis(
    trials: list[list[dict]],
    questions: dict,
    verified: dict,
) -> dict:
    """Regrade original answers and measure correction effects."""

    from .finance_eval import question_checks

    groups = group_questions(trials)

    before_rates = []
    after_rates = []

    attempted = 0
    successful = 0
    improved = 0
    regressed = 0

    extra_input_tokens = 0
    extra_output_tokens = 0
    extra_latency = 0.0

    details = []

    for question_id, rows in groups.items():
        question = questions[question_id]

        before = []
        after = []

        for trial_number, row in enumerate(rows, start=1):
            correction_attempted = row["correction_attempted"]
            correction_succeeded = row["correction_succeeded"]

            if correction_succeeded and not correction_attempted:
                raise ValueError(
                    f"Invalid correction flags for {question_id}."
                )

            if (
                correction_succeeded
                and row.get("original_answer") is None
            ):
                raise ValueError(
                    f"Missing original answer for {question_id}."
                )

            original = row.get("original_answer")

            if original is None:
                original = row["answer"]

            final_check = question_checks(
                question,
                verified,
                row["answer"],
                row["trace"],
            )

            if (
                final_check["passed"] != row["passed"]
                or final_check["components"] != row["components"]
            ):
                raise ValueError(
                    f"Current grader differs from saved result "
                    f"for {question_id}, trial {trial_number}."
                )

            initial_check = question_checks(
                question,
                verified,
                original,
                row["trace"],
            )

            initial_pass = bool(initial_check["passed"])
            final_pass = bool(row["passed"])

            before.append(float(initial_pass))
            after.append(float(final_pass))

            attempted += int(correction_attempted)
            successful += int(correction_succeeded)

            improved += int(
                not initial_pass and final_pass
            )

            regressed += int(
                initial_pass and not final_pass
            )

            extra_input_tokens += row[
                "correction_input_tokens"
            ]

            extra_output_tokens += row[
                "correction_output_tokens"
            ]

            extra_latency += row[
                "correction_latency_s"
            ]

            if correction_attempted:
                details.append({
                    "trial": trial_number,
                    "id": question_id,
                    "before": initial_pass,
                    "after": final_pass,
                    "correction_succeeded": (
                        correction_succeeded
                    ),
                })

        before_rates.append(mean(before))
        after_rates.append(mean(after))

    difference, lower, upper = paired_bootstrap_diff(
        after_rates,
        before_rates,
        n_boot=N_BOOT,
        seed=SEED,
    )

    return {
        "attempted": attempted,
        "successful": successful,
        "unsuccessful": attempted - successful,
        "success_rate": (
            successful / attempted
            if attempted
            else None
        ),
        "before": confidence_interval(before_rates),
        "after": confidence_interval(after_rates),
        "improved": improved,
        "regressed": regressed,
        "net_improvement": {
            "mean": difference,
            "lower": lower,
            "upper": upper,
        },
        "extra_input_tokens": extra_input_tokens,
        "extra_output_tokens": extra_output_tokens,
        "extra_total_tokens": (
            extra_input_tokens + extra_output_tokens
        ),
        "extra_latency_s": round(extra_latency, 3),
        "details": details,
    }