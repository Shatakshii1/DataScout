"""Central configuration for DataScout."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


if os.getenv("DATASCOUT_TOOL_PROCESS") != "1":
    load_dotenv()


@dataclass(frozen=True)
class Settings:
    db_path: Path
    embed_backend: str
    embed_model: str
    model: str
    max_agent_steps: int
    provider: str = "groq"


def get_settings() -> Settings:

    provider = os.getenv(
        "DATASCOUT_PROVIDER", "groq"
    ).strip().lower()

    if provider not in ("groq", "anthropic"):
        raise ValueError(
            f"Unsupported provider: {provider}"
        )

    if provider == "groq":
        model = os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-20b"
        )
    else:
        model = os.getenv(
            "DATASCOUT_MODEL",
            "claude-haiku-5-5"
        )

    return Settings(
        db_path=Path(
            os.getenv("DATASCOUT_DB", "datascout.db")
        ),

        embed_backend=os.getenv(
            "DATASCOUT_EMBEDDER",
            "fastembed"
        ).lower(),

        embed_model=os.getenv(
            "DATASCOUT_EMBED_MODEL",
            "BAAI/bge-small-en-v1.5"
        ),

        model=model,

        max_agent_steps=int(
            os.getenv("DATASCOUT_MAX_STEPS", "6")
        ),

        provider=provider
    )