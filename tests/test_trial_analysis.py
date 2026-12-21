"""Tests for repeated-trial statistical analysis."""

from copy import deepcopy

import pytest

from datascout.trial_analysis import (
    category_performance,
    component_performance,
    confidence_interval,
    consistency_analysis,
    correction_analysis,
    efficiency_analysis,
    failure_analysis,
    group_questions,
    overall_performance,
    validate_trials,
)


def make_result(
    question_id,
    passed,
    category="sql",
):
    return {
        "id": question_id,
        "question": f"Question {question_id}",
        "category": category,
        "split": "dev",
        "passed": passed,
        "answer": "final answer",
        "original_answer": None,
        "components": {
            "numbers": True,
            "citations": passed,
            "grounded": True,
        },
        "tokens_in": 100,
        "tokens_out": 50,
        "latency_s": 2.0,
        "trace": [{"name": "example_tool"}],
        "citation_validation": {
            "final": {
                "errors": (
                    []
                    if passed
                    else ["missing_financial_citation"]
                )
            }
        },
        "correction_attempted": False,
        "correction_succeeded": False,
        "correction_input_tokens": 0,
        "correction_output_tokens": 0,
        "correction_latency_s": 0.0,
    }


@pytest.fixture
def trials():
    return [
        [
            make_result("q01", True),
            make_result("q02", True),
            make_result("q03", False, "text"),
        ],
        [
            make_result("q01", True),
            make_result("q02", False),
            make_result("q03", False, "text"),
        ],
        [
            make_result("q01", True),
            make_result("q02", True),
            make_result("q03", False, "text"),
        ],
    ]


def test_valid_trials(trials):
    validate_trials(trials)


def test_reject_single_trial(trials):
    with pytest.raises(ValueError):
        validate_trials(trials[:1])


def test_reject_empty_trials():
    with pytest.raises(ValueError):
        validate_trials([[], []])


def test_reject_duplicate_question(trials):
    trials[0].append(
        deepcopy(trials[0][0])
    )

    with pytest.raises(ValueError, match="Duplicate"):
        validate_trials(trials)


def test_reject_missing_question(trials):
    trials[1].pop()

    with pytest.raises(ValueError, match="mismatch"):
        validate_trials(trials)


def test_reject_changed_question(trials):
    trials[1][0]["question"] = "Different question"

    with pytest.raises(ValueError, match="mismatch"):
        validate_trials(trials)


def test_reject_changed_category(trials):
    trials[1][0]["category"] = "combined"

    with pytest.raises(ValueError, match="mismatch"):
        validate_trials(trials)


def test_reject_test_split(trials):
    trials[0][0]["split"] = "test"

    with pytest.raises(ValueError):
        validate_trials(trials)


def test_reject_invalid_pass_type(trials):
    trials[0][0]["passed"] = "True"

    with pytest.raises(ValueError):
        validate_trials(trials)


def test_group_questions(trials):
    groups = group_questions(trials)

    assert len(groups) == 3

    assert len(groups["q01"]) == 3
    assert len(groups["q02"]) == 3
    assert len(groups["q03"]) == 3


def test_question_order_does_not_matter(trials):
    baseline = overall_performance(trials)

    trials[1].reverse()

    reordered = overall_performance(trials)

    assert baseline == reordered


def test_overall_performance(trials):
    result = overall_performance(trials)

    assert result["n_trials"] == 3
    assert result["n_questions"] == 3
    assert result["n_responses"] == 9
    assert result["total_passed"] == 5

    assert result["strict_pass_rate"]["mean"] == (
        pytest.approx(5 / 9)
    )


def test_bootstrap_uses_questions_not_responses(trials):
    result = overall_performance(trials)

    assert result["strict_pass_rate"]["n_questions"] == 3
    assert result["n_responses"] == 9

    expected = confidence_interval(
        [1.0, 2 / 3, 0.0]
    )

    assert result["strict_pass_rate"] == expected


def test_bootstrap_reproducible():
    values = [1.0, 0.5, 0.0, 1.0]

    first = confidence_interval(values)
    second = confidence_interval(values)

    assert first == second


def test_bootstrap_all_pass():
    result = confidence_interval(
        [1.0, 1.0, 1.0]
    )

    assert result["mean"] == 1.0
    assert result["lower"] == 1.0
    assert result["upper"] == 1.0


def test_bootstrap_all_fail():
    result = confidence_interval(
        [0.0, 0.0, 0.0]
    )

    assert result["mean"] == 0.0
    assert result["lower"] == 0.0
    assert result["upper"] == 0.0


def test_bootstrap_reject_empty():
    with pytest.raises(ValueError):
        confidence_interval([])


def test_category_performance(trials):
    result = category_performance(trials)

    assert result["sql"]["mean"] == pytest.approx(
        5 / 6
    )

    assert result["text"]["mean"] == 0.0

    assert result["sql"]["n_questions"] == 2
    assert result["text"]["n_questions"] == 1


def test_component_performance(trials):
    result = component_performance(trials)

    assert result["numbers"]["mean"] == 1.0
    assert result["grounded"]["mean"] == 1.0

    assert result["citations"]["mean"] == (
        pytest.approx(5 / 9)
    )


def test_reject_component_mismatch(trials):
    del trials[1][0]["components"]["numbers"]

    with pytest.raises(ValueError, match="Component"):
        component_performance(trials)


def test_consistency_classification(trials):
    result = consistency_analysis(trials)

    assert result["always_pass"] == 1
    assert result["sometimes_pass"] == 1
    assert result["never_pass"] == 1

    assert result["consistency_rate"] == (
        pytest.approx(2 / 3)
    )

    assert result["questions"]["q01"]["classification"] == (
        "always_pass"
    )

    assert result["questions"]["q02"]["classification"] == (
        "sometimes_pass"
    )

    assert result["questions"]["q03"]["classification"] == (
        "never_pass"
    )


def test_efficiency_analysis(trials):
    result = efficiency_analysis(trials)

    assert result["input_tokens"] == 900
    assert result["output_tokens"] == 450
    assert result["total_tokens"] == 1350

    assert result["mean_tokens"] == 150

    assert result["total_tool_calls"] == 9
    assert result["mean_tool_calls"] == 1

    assert result["mean_latency_s"] == 2.0
    assert result["median_latency_s"] == 2.0
    assert result["p95_latency_s"] == 2.0

    assert result["total_recorded_latency_s"] == 18.0


def test_latency_percentiles(trials):
    latencies = iter(range(1, 10))

    for trial in trials:
        for row in trial:
            row["latency_s"] = next(latencies)

    result = efficiency_analysis(trials)

    assert result["median_latency_s"] == 5.0

    assert result["p95_latency_s"] == (
        pytest.approx(8.6)
    )


def test_failure_analysis(trials):
    result = failure_analysis(trials)

    assert result["total_failures"] == 4

    assert result["by_component"]["citations"] == 4

    assert result["by_question"]["q02"] == 1
    assert result["by_question"]["q03"] == 3

    assert result["validation_errors"][
        "missing_financial_citation"
    ] == 4


def test_correction_effectiveness(monkeypatch):
    trials = [
        [make_result("q01", True)],
        [make_result("q01", True)],
    ]

    for trial in trials:
        row = trial[0]

        row["original_answer"] = "missing citation"
        row["correction_attempted"] = True
        row["correction_succeeded"] = True
        row["correction_input_tokens"] = 20
        row["correction_output_tokens"] = 10
        row["correction_latency_s"] = 0.5

    def fake_check(question, verified, answer, trace):
        passed = answer == "final answer"

        return {
            "passed": passed,
            "components": {
                "numbers": True,
                "citations": passed,
                "grounded": True,
            },
        }

    monkeypatch.setattr(
        "datascout.finance_eval.question_checks",
        fake_check,
    )

    result = correction_analysis(
        trials,
        {"q01": {}},
        {},
    )

    assert result["attempted"] == 2
    assert result["successful"] == 2
    assert result["unsuccessful"] == 0

    assert result["improved"] == 2
    assert result["regressed"] == 0

    assert result["before"]["mean"] == 0.0
    assert result["after"]["mean"] == 1.0

    assert result["net_improvement"]["mean"] == 1.0

    assert result["extra_total_tokens"] == 60
    assert result["extra_latency_s"] == 1.0


def test_reject_missing_original_answer():
    trials = [
        [make_result("q01", True)],
        [make_result("q01", True)],
    ]

    trials[0][0]["correction_attempted"] = True
    trials[0][0]["correction_succeeded"] = True

    with pytest.raises(
        ValueError,
        match="Missing original answer",
    ):
        correction_analysis(
            trials,
            {"q01": {}},
            {},
        )


def test_reject_changed_grader(monkeypatch, trials):
    def incompatible_grader(
        question,
        verified,
        answer,
        trace,
    ):
        return {
            "passed": False,
            "components": {},
        }

    monkeypatch.setattr(
        "datascout.finance_eval.question_checks",
        incompatible_grader,
    )

    with pytest.raises(
        ValueError,
        match="Current grader differs",
    ):
        correction_analysis(
            trials,
            {
                "q01": {},
                "q02": {},
                "q03": {},
            },
            {},
        )