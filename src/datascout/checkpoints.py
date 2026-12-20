"""Checkpoint management for development evaluations."""

from __future__ import annotations

import json
from pathlib import Path


def save_checkpoint(
    path: str | Path,
    metadata: dict,
    results: list[dict],
) -> None:

    if metadata["benchmark"]["split"] != "dev":
        raise ValueError("Only dev evaluations can be checkpointed.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "metadata": metadata,
        "completed_questions": len(results),
        "results": results,
    }

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )

    temporary.replace(path)


def load_checkpoint(
    path: str | Path,
    metadata: dict,
    rows: list[dict],
) -> list[dict]:

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    checkpoint = json.loads(
        path.read_text(encoding="utf-8")
    )

    previous = checkpoint["metadata"]

    if metadata["benchmark"]["split"] != "dev":
        raise ValueError("Only dev evaluations can be resumed.")

    checks = {
        "model": (
            previous["model"],
            metadata["model"],
        ),
        "benchmark": (
            previous["benchmark"],
            metadata["benchmark"],
        ),
        "prompt": (
            previous["code"]["prompt_sha256"],
            metadata["code"]["prompt_sha256"],
        ),
        "source code": (
            previous["code"]["source_fingerprint"],
            metadata["code"]["source_fingerprint"],
        ),
        "trial": (
            previous["trial"],
            metadata["trial"],
        ),
        "judge configuration": (
            previous["judge_enabled"],
            metadata["judge_enabled"],
        ),
    }

    for name, (old, new) in checks.items():
        if old != new:
            raise ValueError(
                f"Cannot resume: {name} has changed."
            )

    results = checkpoint["results"]

    if checkpoint["completed_questions"] != len(results):
        raise ValueError("Invalid checkpoint question count.")

    expected_ids = [r["id"] for r in rows]
    completed_ids = [r["id"] for r in results]

    if len(completed_ids) != len(set(completed_ids)):
        raise ValueError("Duplicate checkpoint questions.")

    if completed_ids != expected_ids[:len(results)]:
        raise ValueError("Checkpoint question order mismatch.")

    if any(r.get("split") != "dev" for r in results):
        raise ValueError("Invalid checkpoint split.")

    return results