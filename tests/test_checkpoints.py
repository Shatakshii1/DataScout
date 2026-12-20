from copy import deepcopy

import pytest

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