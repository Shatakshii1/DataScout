import sqlite3

import pytest

from datascout.dataset_fingerprint import dataset_fingerprint


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "test.db"

    conn = sqlite3.connect(path)

    conn.executescript("""
        CREATE TABLE companies (
            cik INTEGER,
            ticker TEXT,
            name TEXT,
            fy_rule TEXT
        );

        CREATE TABLE financial_metrics (
            cik INTEGER,
            metric TEXT,
            fiscal_year INTEGER,
            period_start TEXT,
            period_end TEXT,
            value NUMERIC,
            unit TEXT,
            tag TEXT,
            accession TEXT,
            form TEXT,
            filed TEXT,
            n_versions INTEGER,
            restated INTEGER
        );

        CREATE TABLE documents (
            doc_id TEXT,
            title TEXT,
            fingerprint TEXT,
            body TEXT,
            n_chunks INTEGER,
            ingested_at TEXT,
            meta TEXT
        );

        CREATE TABLE chunks (
            id INTEGER,
            doc_id TEXT,
            ord INTEGER,
            section TEXT,
            context TEXT,
            text TEXT,
            embedding BLOB
        );

        CREATE TABLE agent_runs (
            id INTEGER,
            answer TEXT
        );

        INSERT INTO companies
        VALUES (1, 'ACME', 'Acme Corporation', 'calendar');

        INSERT INTO financial_metrics
        VALUES (
            1, 'revenue', 2025,
            '2025-01-01', '2025-12-31',
            1000000, 'USD', 'Revenue',
            '0000000001-25-000001',
            '10-K', '2026-01-01', 1, 0
        );

        INSERT INTO documents
        VALUES (
            'doc1', 'Annual Report', 'abc',
            'Financial information', 1,
            '2026-01-01', '{}'
        );

        INSERT INTO chunks
        VALUES (
            1, 'doc1', 0, 'Risk Factors',
            'Context', 'Supply chain risks', X'010203'
        );
    """)

    conn.commit()
    conn.close()

    return path


def update_database(path, query):
    conn = sqlite3.connect(path)

    try:
        conn.execute(query)
        conn.commit()
    finally:
        conn.close()


def test_fingerprint_is_deterministic(database):
    first = dataset_fingerprint(database)
    second = dataset_fingerprint(database)

    assert first == second


def test_financial_change_detected(database):
    before = dataset_fingerprint(database)

    update_database(
        database,
        "UPDATE financial_metrics SET value = 2000000"
    )

    after = dataset_fingerprint(database)

    assert before["sha256"] != after["sha256"]

    assert (
        before["tables"]["financial_metrics"]
        != after["tables"]["financial_metrics"]
    )


def test_document_change_detected(database):
    before = dataset_fingerprint(database)

    update_database(
        database,
        "UPDATE documents SET body = 'Updated report'"
    )

    after = dataset_fingerprint(database)

    assert before["sha256"] != after["sha256"]


def test_embedding_change_detected(database):
    before = dataset_fingerprint(database)

    update_database(
        database,
        "UPDATE chunks SET embedding = X'040506'"
    )

    after = dataset_fingerprint(database)

    assert before["sha256"] != after["sha256"]


def test_company_change_detected(database):
    before = dataset_fingerprint(database)

    update_database(
        database,
        "UPDATE companies SET fy_rule = 'custom'"
    )

    after = dataset_fingerprint(database)

    assert before["sha256"] != after["sha256"]


def test_agent_logs_do_not_change_fingerprint(database):
    before = dataset_fingerprint(database)

    update_database(
        database,
        "INSERT INTO agent_runs VALUES (1, 'Example answer')"
    )

    after = dataset_fingerprint(database)

    assert before == after


def test_ingestion_timestamp_is_ignored(database):
    before = dataset_fingerprint(database)

    update_database(
        database,
        "UPDATE documents SET ingested_at = '2026-12-19'"
    )

    after = dataset_fingerprint(database)

    assert before == after


def test_missing_database_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        dataset_fingerprint(tmp_path / "missing.db")