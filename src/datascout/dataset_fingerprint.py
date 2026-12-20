"""Deterministic fingerprinting of financial and retrieval datasets."""

from __future__ import annotations

import hashlib
import json
import sqlite3

from contextlib import closing
from pathlib import Path
from typing import Any


FINGERPRINT_VERSION = 1


TABLE_QUERIES = {
    "companies": """
        SELECT
            cik,
            ticker,
            name,
            fy_rule
        FROM companies
        ORDER BY cik
    """,

    "financial_metrics": """
        SELECT
            cik,
            metric,
            fiscal_year,
            period_start,
            period_end,
            value,
            unit,
            tag,
            accession,
            form,
            filed,
            n_versions,
            restated
        FROM financial_metrics
        ORDER BY cik, metric, fiscal_year, accession
    """,

    "documents": """
        SELECT
            doc_id,
            title,
            fingerprint,
            body,
            n_chunks,
            meta
        FROM documents
        ORDER BY doc_id
    """,

    "chunks": """
        SELECT
            doc_id,
            ord,
            section,
            context,
            text,
            embedding
        FROM chunks
        ORDER BY doc_id, ord
    """,
}


def _normalize_value(value: Any) -> Any:
    """Convert binary database values into stable representations."""

    if isinstance(value, bytes):
        return {
            "binary_sha256": hashlib.sha256(
                value
            ).hexdigest()
        }

    return value


def _hash_table(
    connection: sqlite3.Connection,
    query: str,
) -> dict:
    """Hash table contents without loading all rows into memory."""

    digest = hashlib.sha256()
    count = 0

    cursor = connection.execute(query)

    for row in cursor:

        normalized = [
            _normalize_value(value)
            for value in row
        ]

        serialized = json.dumps(
            normalized,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )

        digest.update(serialized.encode("utf-8"))
        digest.update(b"\n")

        count += 1

    return {
        "rows": count,
        "sha256": digest.hexdigest(),
    }


def dataset_fingerprint(
    db_path: str | Path,
) -> dict:
    """Generate a reproducible fingerprint of the indexed dataset."""

    path = Path(db_path).resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"Database not found: {path}"
        )

    tables = {}

    uri = path.as_uri() + "?mode=ro"

    with closing(
        sqlite3.connect(uri, uri=True)
    ) as connection:

        connection.execute("BEGIN")

        for table, query in TABLE_QUERIES.items():

            tables[table] = _hash_table(
                connection,
                query,
            )

    manifest = {
        "fingerprint_version": FINGERPRINT_VERSION,
        "tables": tables,
    }

    serialized = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
    )

    fingerprint = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

    return {
        "fingerprint_version": FINGERPRINT_VERSION,
        "sha256": fingerprint,
        "tables": tables,
    }