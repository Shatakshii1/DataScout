"""Reproducible experiment tracking for DataScout."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import uuid

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BENCHMARK_VERSION = "2.0"


def file_hash(path: str | Path) -> str:
    """Calculate a SHA-256 fingerprint of a file."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def git_output(*args: str) -> str | None:
    """Read Git metadata without requiring Git at runtime."""

    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()

    except (OSError, subprocess.SubprocessError):
        return None


def create_metadata(
    *,
    provider: str,
    model: str,
    prompt: str,
    questions_path: str | Path,
    verified_path: str | Path,
    split: str,
    question_count: int,
    trial: int = 1,
) -> dict[str, Any]:

    now = datetime.now(timezone.utc)

    run_id = (
        now.strftime("%Y%m%d-%H%M%S")
        + f"_{split}_"
        + uuid.uuid4().hex[:8]
    )

    git_status = git_output("status", "--porcelain")

    return {
        "run_id": run_id,
        "timestamp_utc": now.isoformat(),
        "status": "running",
        "trial": trial,

        "model": {
            "provider": provider,
            "name": model,
        },

        "code": {
            "git_commit": git_output("rev-parse", "HEAD"),
            "git_branch": git_output(
                "branch", "--show-current"
            ),
            "uncommitted_changes": (
                bool(git_status)
                if git_status is not None
                else None
            ),
            "prompt_sha256": text_hash(prompt),
        },

        "benchmark": {
            "version": BENCHMARK_VERSION,
            "split": split,
            "question_count": question_count,
            "questions_sha256": file_hash(questions_path),
            "reference_values_sha256": file_hash(
                verified_path
            ),
        },

        "environment": {
            "python_version": platform.python_version(),
            "operating_system": platform.system(),
        },
    }


def save_metadata(
    metadata: dict[str, Any],
    runs_dir: str | Path,
) -> Path:

    directory = Path(runs_dir)
    directory.mkdir(parents=True, exist_ok=True)

    path = directory / (
        metadata["run_id"] + ".metadata.json"
    )

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    temporary.replace(path)

    return path