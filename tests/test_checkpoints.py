from copy import deepcopy
from types import SimpleNamespace

import pytest

from datascout.finance_eval import run_agent_eval

from datascout.checkpoints import (
    load_checkpoint,
    save_checkpoint,
)


@pytest.fixture
def metadata():
    return {
        "model": {
            "provider": "groq",
            "name": "test-model",
        },
        "benchmark": {
            "split": "dev",
            "version": "2.0",
            "questions_sha256": "abc",
        },
        "code": {
            "prompt_sha256": "prompt1",
            "source_fingerprint": "source1",
        },
        "trial": 1,
        "judge_enabled": False,
    }


@pytest.fixture
def rows():
    return [
        {"id": "q01", "split": "dev"},
        {"id": "q02", "split": "dev"},
        {"id": "q03", "split": "dev"},
    ]


def test_checkpoint_roundtrip(tmp_path, metadata, rows):
    path = tmp_path / "checkpoint.json"

    save_checkpoint(path, metadata, rows[:2])

    restored = load_checkpoint(path, metadata, rows)

    assert restored == rows[:2]


def test_reject_changed_model(tmp_path, metadata, rows):
    path = tmp_path / "checkpoint.json"

    save_checkpoint(path, metadata, rows[:1])

    changed = deepcopy(metadata)
    changed["model"]["name"] = "different-model"

    with pytest.raises(ValueError, match="model"):
        load_checkpoint(path, changed, rows)


def test_reject_changed_prompt(tmp_path, metadata, rows):
    path = tmp_path / "checkpoint.json"

    save_checkpoint(path, metadata, rows[:1])

    changed = deepcopy(metadata)
    changed["code"]["prompt_sha256"] = "new"

    with pytest.raises(ValueError, match="prompt"):
        load_checkpoint(path, changed, rows)


def test_reject_changed_trial(tmp_path, metadata, rows):
    path = tmp_path / "checkpoint.json"

    save_checkpoint(path, metadata, rows[:1])

    changed = deepcopy(metadata)
    changed["trial"] = 2

    with pytest.raises(ValueError, match="trial"):
        load_checkpoint(path, changed, rows)


def test_reject_duplicate_questions(tmp_path, metadata, rows):
    path = tmp_path / "checkpoint.json"

    save_checkpoint(path, metadata, [rows[0], rows[0]])

    with pytest.raises(ValueError, match="Duplicate"):
        load_checkpoint(path, metadata, rows)


def test_reject_test_split(tmp_path, metadata, rows):
    path = tmp_path / "checkpoint.json"

    metadata["benchmark"]["split"] = "test"

    with pytest.raises(ValueError):
        save_checkpoint(path, metadata, rows)


def test_reject_missing_checkpoint(tmp_path, metadata, rows):
    path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_checkpoint(path, metadata, rows)

# -------------------------------------------------------------------
# Evaluation recovery integration tests
# -------------------------------------------------------------------

class SimulatedAgent:
    """Simulate agent responses without external API requests."""

    def __init__(self, fail_at=None):
        self.fail_at = fail_at
        self.calls = []

    def reset(self):
        pass

    async def ask(self, question):
        self.calls.append(question)

        if (
            self.fail_at is not None
            and len(self.calls) == self.fail_at
        ):
            raise RuntimeError("Simulated API interruption")

        return SimpleNamespace(
            answer="The requested data is unavailable.",
            status="ok",
            steps=1,
            input_tokens=100,
            output_tokens=20,
            latency_s=0.1,
            trace=[],
        )


def build_evaluation_rows():
    return [
        {
            "id": f"q{i:02d}",
            "split": "dev",
            "category": "unanswerable",
            "question": f"Simulated financial question {i}",
            "expected": {
                "abstain": True,
            },
        }
        for i in range(1, 6)
    ]


@pytest.mark.asyncio
async def test_interrupted_evaluation_resumes(
    tmp_path,
    metadata,
):
    rows = build_evaluation_rows()

    path = tmp_path / "interrupted.checkpoint.json"

    first_agent = SimulatedAgent(fail_at=4)

    def save_progress(results):
        save_checkpoint(
            path,
            metadata,
            results,
        )

    # First three questions succeed.
    # The fourth request fails.
    with pytest.raises(
        RuntimeError,
        match="Simulated API interruption",
    ):
        await run_agent_eval(
            rows,
            {},
            first_agent,
            on_question_complete=save_progress,
        )

    assert path.exists()
    assert len(first_agent.calls) == 4

    # Recover the completed questions.
    restored = load_checkpoint(
        path,
        metadata,
        rows,
    )

    assert len(restored) == 3

    assert [r["id"] for r in restored] == [
        "q01",
        "q02",
        "q03",
    ]

    original_results = deepcopy(restored)

    # Resume using a new session.
    second_agent = SimulatedAgent()

    final_results = await run_agent_eval(
        rows,
        {},
        second_agent,
        initial_results=restored,
        on_question_complete=save_progress,
    )

    # Only unfinished questions are executed.
    assert second_agent.calls == [
        "Simulated financial question 4",
        "Simulated financial question 5",
    ]

    assert len(final_results) == 5

    # Previously completed results remain unchanged.
    assert final_results[:3] == original_results

    # Every question appears exactly once.
    ids = [r["id"] for r in final_results]

    assert len(ids) == len(set(ids))

    assert ids == [
        "q01",
        "q02",
        "q03",
        "q04",
        "q05",
    ]

    # The final checkpoint contains all results.
    completed = load_checkpoint(
        path,
        metadata,
        rows,
    )

    assert completed == final_results


@pytest.mark.asyncio
async def test_completed_checkpoint_skips_all_questions(
    tmp_path,
    metadata,
):
    rows = build_evaluation_rows()

    path = tmp_path / "completed.checkpoint.json"

    first_agent = SimulatedAgent()

    completed = await run_agent_eval(
        rows,
        {},
        first_agent,
    )

    save_checkpoint(path, metadata, completed)

    restored = load_checkpoint(
        path,
        metadata,
        rows,
    )

    second_agent = SimulatedAgent()

    results = await run_agent_eval(
        rows,
        {},
        second_agent,
        initial_results=restored,
    )

    assert len(second_agent.calls) == 0
    assert results == completed


@pytest.mark.asyncio
async def test_resumed_results_match_uninterrupted_run(
    tmp_path,
    metadata,
):
    rows = build_evaluation_rows()

    baseline_agent = SimulatedAgent()

    baseline = await run_agent_eval(
        rows,
        {},
        baseline_agent,
    )

    path = tmp_path / "comparison.checkpoint.json"

    interrupted_agent = SimulatedAgent(fail_at=3)

    def save_progress(results):
        save_checkpoint(path, metadata, results)

    with pytest.raises(RuntimeError):
        await run_agent_eval(
            rows,
            {},
            interrupted_agent,
            on_question_complete=save_progress,
        )

    restored = load_checkpoint(
        path,
        metadata,
        rows,
    )

    resumed_agent = SimulatedAgent()

    recovered = await run_agent_eval(
        rows,
        {},
        resumed_agent,
        initial_results=restored,
    )

    assert recovered == baseline

    assert len(resumed_agent.calls) == 3


def test_reject_changed_source_code(
    tmp_path,
    metadata,
    rows,
):
    path = tmp_path / "checkpoint.json"

    save_checkpoint(path, metadata, rows[:1])

    changed = deepcopy(metadata)

    changed["code"]["source_fingerprint"] = (
        "different-source"
    )

    with pytest.raises(ValueError, match="source code"):
        load_checkpoint(path, changed, rows)


def test_reject_changed_benchmark(
    tmp_path,
    metadata,
    rows,
):
    path = tmp_path / "checkpoint.json"

    save_checkpoint(path, metadata, rows[:1])

    changed = deepcopy(metadata)

    changed["benchmark"]["questions_sha256"] = (
        "different-benchmark"
    )

    with pytest.raises(ValueError, match="benchmark"):
        load_checkpoint(path, changed, rows)


def test_reject_changed_judge_configuration(
    tmp_path,
    metadata,
    rows,
):
    path = tmp_path / "checkpoint.json"

    save_checkpoint(path, metadata, rows[:1])

    changed = deepcopy(metadata)

    changed["judge_enabled"] = True

    with pytest.raises(
        ValueError,
        match="judge configuration",
    ):
        load_checkpoint(path, changed, rows)


def test_reject_incorrect_question_order(
    tmp_path,
    metadata,
    rows,
):
    path = tmp_path / "checkpoint.json"

    save_checkpoint(
        path,
        metadata,
        [rows[1], rows[0]],
    )

    with pytest.raises(
        ValueError,
        match="order mismatch",
    ):
        load_checkpoint(path, metadata, rows)