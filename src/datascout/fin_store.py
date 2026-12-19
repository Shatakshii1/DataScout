"""Structured-data tables, living in the same SQLite file as the document index.

Plain, portable SQL on purpose (types, constraints, UNIQUE keys, foreign keys), so moving to PostgreSQL later is
mostly a driver swap. I have NOT tested this against Postgres.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .edgar import filing_index_url
from .facts import Observation, ResolvedFact
from .store import Store, _now

FIN_SCHEMA = """
CREATE TABLE IF NOT EXISTS companies(
    cik INTEGER PRIMARY KEY,
    ticker TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    fy_rule TEXT NOT NULL DEFAULT 'end_year'
);
CREATE TABLE IF NOT EXISTS raw_files(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    bytes INTEGER NOT NULL,
    retrieved_at TEXT NOT NULL,
    UNIQUE(url, sha256)
);
CREATE TABLE IF NOT EXISTS fact_observations(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cik INTEGER NOT NULL REFERENCES companies(cik),
    metric TEXT NOT NULL,
    tag TEXT NOT NULL,
    unit TEXT NOT NULL,
    period_start TEXT NOT NULL,
    period_end TEXT NOT NULL,
    value NUMERIC NOT NULL,
    accession TEXT NOT NULL,
    form TEXT NOT NULL,
    filed TEXT NOT NULL,
    fy_reported INTEGER,
    fp_reported TEXT,
    raw_file_id INTEGER REFERENCES raw_files(id),
    UNIQUE(cik, metric, tag, period_start, period_end, accession)
);
CREATE TABLE IF NOT EXISTS financial_metrics(
    cik INTEGER NOT NULL REFERENCES companies(cik),
    metric TEXT NOT NULL,
    fiscal_year INTEGER NOT NULL,
    period_start TEXT NOT NULL,
    period_end TEXT NOT NULL,
    value NUMERIC NOT NULL,
    unit TEXT NOT NULL,
    tag TEXT NOT NULL,
    accession TEXT NOT NULL,
    form TEXT NOT NULL,
    filed TEXT NOT NULL,
    n_versions INTEGER NOT NULL,
    restated INTEGER NOT NULL,
    PRIMARY KEY(cik, metric, period_start, period_end)
);
CREATE INDEX IF NOT EXISTS idx_fm_lookup ON financial_metrics(cik, metric, fiscal_year);
CREATE TABLE IF NOT EXISTS pipeline_runs(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    step TEXT NOT NULL,
    subject TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT ''
);
"""


class FinStore(Store):
    def __init__(self, path: str | Path):
        super().__init__(path)
        with self._tx() as c:
            c.executescript(FIN_SCHEMA)

    # ---- companies / provenance -------------------------------------------------
    def upsert_company(self, cik: int, ticker: str, name: str, fy_rule: str) -> None:
        with self._tx() as c:
            c.execute("INSERT INTO companies(cik,ticker,name,fy_rule) VALUES(?,?,?,?) ON CONFLICT(cik) DO UPDATE SET "
                      "ticker=excluded.ticker, name=excluded.name, fy_rule=excluded.fy_rule", (cik, ticker.upper(), name, fy_rule))

    def get_company(self, ticker: str) -> dict | None:
        with self._tx() as c:
            r = c.execute("SELECT * FROM companies WHERE ticker=?", (ticker.upper(),)).fetchone()
        return dict(r) if r else None

    def list_companies(self) -> list[dict]:
        with self._tx() as c:
            return [dict(r) for r in c.execute("SELECT * FROM companies ORDER BY ticker")]

    def record_raw_file(self, url: str, path: Path, sha256: str, nbytes: int) -> int:
        """Get-or-create: the same bytes fetched twice are one provenance record."""
        with self._tx() as c:
            c.execute("INSERT OR IGNORE INTO raw_files(url,path,sha256,bytes,retrieved_at) VALUES(?,?,?,?,?)",
                      (url, str(path), sha256, nbytes, _now()))
            return c.execute("SELECT id FROM raw_files WHERE url=? AND sha256=?", (url, sha256)).fetchone()["id"]

    def raw_file(self, raw_id: int) -> dict | None:
        with self._tx() as c:
            r = c.execute("SELECT * FROM raw_files WHERE id=?", (raw_id,)).fetchone()
        return dict(r) if r else None

    # ---- observations (append-only) and resolved metrics (derived) ----------------
    def insert_observations(self, obs: list[Observation], raw_file_id: int | None) -> int:
        n = 0
        with self._tx() as c:
            for o in obs:
                cur = c.execute(
                    "INSERT OR IGNORE INTO fact_observations(cik,metric,tag,unit,period_start,period_end,value,accession,form,"
                    "filed,fy_reported,fp_reported,raw_file_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (o.cik, o.metric, o.tag, o.unit, o.period_start, o.period_end, o.value, o.accession, o.form, o.filed,
                     o.fy_reported, o.fp_reported, raw_file_id))
                n += cur.rowcount
        return n

    def observations(self, cik: int) -> list[Observation]:
        with self._tx() as c:
            rows = c.execute("SELECT * FROM fact_observations WHERE cik=?", (cik,)).fetchall()
        return [Observation(r["cik"], r["metric"], r["tag"], r["unit"], r["period_start"], r["period_end"], r["value"],
                            r["accession"], r["form"], r["filed"], r["fy_reported"], r["fp_reported"]) for r in rows]

    def replace_metrics(self, cik: int, facts: list[ResolvedFact]) -> None:
        with self._tx() as c:
            c.execute("DELETE FROM financial_metrics WHERE cik=?", (cik,))
            c.executemany(
                "INSERT INTO financial_metrics VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(cik, f.metric, f.fiscal_year, f.period_start, f.period_end, f.value, f.unit, f.tag, f.accession, f.form,
                  f.filed, f.n_versions, int(f.restated)) for f in facts])

    def metric_rows(self, ticker: str, metric: str | None = None) -> list[dict]:
        sql = ("SELECT m.*, c.ticker, c.name FROM financial_metrics m JOIN companies c USING(cik) WHERE c.ticker=?")
        params: list = [ticker.upper()]
        if metric:
            sql += " AND m.metric=?"
            params.append(metric)
        with self._tx() as c:
            rows = c.execute(sql + " ORDER BY m.metric, m.period_end", params).fetchall()
        return [dict(r) for r in rows]

    def metric_series(self, ticker: str, metric: str, fy_start: int, fy_end: int) -> list[dict]:
        """Rows for fy_start..fy_end with deterministic year-over-year changes computed here, not by the LLM."""
        by_fy = {r["fiscal_year"]: r for r in self.metric_rows(ticker, metric)}
        out = []
        for fy in range(fy_start, fy_end + 1):
            r = by_fy.get(fy)
            if r is None:
                continue
            prior = by_fy.get(fy - 1)
            pv = prior["value"] if prior else None
            out.append({
                "fiscal_year": fy, "period_start": r["period_start"], "period_end": r["period_end"], "value": r["value"],
                "prior_value": pv,
                "change_abs": (r["value"] - pv) if pv is not None else None,
                "change_pct": round((r["value"] - pv) / abs(pv) * 100, 2) if pv not in (None, 0) else None,
                "restated": bool(r["restated"]), "source": {
                    "form": r["form"], "accession": r["accession"], "filed": r["filed"], "xbrl_tag": r["tag"],
                    "filing_url": filing_index_url(r["cik"], r["accession"])}})
        return out

    def coverage(self) -> dict:
        with self._tx() as c:
            rows = c.execute("SELECT c.ticker, c.name, m.metric, MIN(m.fiscal_year) lo, MAX(m.fiscal_year) hi, "
                             "GROUP_CONCAT(m.fiscal_year) years FROM financial_metrics m JOIN companies c USING(cik) "
                             "GROUP BY c.ticker, m.metric ORDER BY c.ticker, m.metric").fetchall()
        cov: dict = {}
        for r in rows:
            comp = cov.setdefault(r["ticker"], {"name": r["name"], "metrics": {}})
            comp["metrics"][r["metric"]] = sorted(int(y) for y in r["years"].split(","))
        return cov

    # ---- pipeline step log (observability + resumability) --------------------------
    def log_step(self, step: str, subject: str, status: str, detail: str = "") -> None:
        with self._tx() as c:
            c.execute("INSERT INTO pipeline_runs(ts,step,subject,status,detail) VALUES(?,?,?,?,?)",
                      (datetime.now(timezone.utc).isoformat(timespec="seconds"), step, subject, status, detail))

    def recent_steps(self, n: int = 20) -> list[dict]:
        with self._tx() as c:
            return [dict(r) for r in c.execute("SELECT * FROM pipeline_runs ORDER BY id DESC LIMIT ?", (n,))]
