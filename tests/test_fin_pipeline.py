import hashlib
from pathlib import Path

from datascout.fin_pipeline import pull_all, rebuild_metrics
from datascout.quality import run_checks


def test_pull_builds_resolved_metrics(fin):
    store, _, _ = fin
    acme = {(r["metric"], r["fiscal_year"]): r for r in store.metric_rows("ACME")}
    assert acme[("revenue", 2025)]["value"] == 130000
    assert acme[("operating_income", 2023)]["value"] == 4200
    assert store.metric_rows("GAMA", "operating_income")[0]["value"] == -300      # losses preserved


def test_rerun_uses_cache_and_adds_nothing(fin, db_path, make_client, fake_sec):
    store, _, _ = fin
    before = len(store.observations(1000001))
    client2 = make_client(fake_sec, store)       # same cache dir
    res = pull_all(client2, store, ["ACME", "BETA"], log=lambda m: None)
    assert client2.network_calls == 0            # ticker map + facts all cached
    assert all(r["new_observations"] == 0 for r in res["ok"])
    assert len(store.observations(1000001)) == before


def test_one_failed_company_does_not_stop_the_rest(db_path, fake_sec, make_client):
    from datascout.fin_store import FinStore
    store = FinStore(db_path)
    res = pull_all(make_client(fake_sec, store), store, ["ZZZZ", "BETA"], log=lambda m: None)
    assert "ZZZZ" in res["failed"] and [r["ticker"] for r in res["ok"]] == ["BETA"]
    steps = {(s["subject"], s["status"]) for s in store.recent_steps(10)}
    assert ("ZZZZ", "failed") in steps and ("BETA", "ok") in steps


def test_provenance_every_value_traces_to_raw_bytes(fin):
    store, _, _ = fin
    obs_by_accn = {o.accession for o in store.observations(1000001)}
    for r in store.metric_rows("ACME"):
        assert r["accession"] in obs_by_accn
    with store._tx() as c:
        rows = c.execute("SELECT raw_file_id FROM fact_observations").fetchall()
        assert rows and all(r["raw_file_id"] is not None for r in rows)
        raw = c.execute("SELECT * FROM raw_files WHERE url LIKE '%companyfacts%'").fetchall()
    for r in raw:
        assert hashlib.sha256(Path(r["path"]).read_bytes()).hexdigest() == r["sha256"]


def test_observations_are_append_only_and_rebuild_is_deterministic(fin):
    store, _, _ = fin
    before = sorted(map(str, store.observations(1000001)))
    snap = store.metric_rows("ACME")
    assert rebuild_metrics(store, "ACME") == len(snap)
    assert store.metric_rows("ACME") == snap
    assert sorted(map(str, store.observations(1000001))) == before


def test_yoy_is_computed_in_code(fin):
    store, _, _ = fin
    s = {r["fiscal_year"]: r for r in store.metric_series("ACME", "rd_expense", 2023, 2025)}
    assert s[2023]["prior_value"] is None and s[2023]["change_pct"] is None
    assert s[2024]["change_abs"] == 450 and s[2024]["restated"] is True
    assert s[2025]["prior_value"] == 2450 and s[2025]["change_abs"] == 650 and s[2025]["change_pct"] == 26.53
    assert s[2025]["source"]["filing_url"].endswith("/000100000125000010/")


def test_quality_checks_flag_real_gaps_and_pass_clean_companies(fin):
    store, _, _ = fin
    issues = run_checks(store, ["ACME", "BETA", "GAMA"], 2023, 2025)
    errors = [i for i in issues if i.severity == "error"]
    assert {i.subject for i in errors} == {"GAMA revenue FY2023", "GAMA revenue FY2024", "GAMA revenue FY2025"}
    assert all(i.check == "missing" for i in errors)
    assert not [i for i in issues if i.subject.startswith(("ACME", "BETA")) and i.severity in ("error", "warn")]
    assert any(i.check == "restated" and "ACME rd_expense FY2024" in i.subject for i in issues)


def test_quality_reports_unknown_company_and_out_of_range_years(fin):
    store, _, _ = fin
    assert run_checks(store, ["NOPE"], 2023, 2025)[0].check == "company_missing"
    far = run_checks(store, ["BETA"], 2023, 2026)
    assert [i.subject for i in far if i.severity == "error"].count("BETA revenue FY2026") == 1


def test_contiguity_check_detects_mislabeled_or_missing_year(fin):
    store, _, _ = fin
    with store._tx() as c:   # simulate a missing middle year
        c.execute("DELETE FROM financial_metrics WHERE metric='revenue' AND cik=1000002 AND fiscal_year=2024")
    issues = run_checks(store, ["BETA"], 2023, 2025)
    assert any(i.check == "contiguity" and "BETA revenue" in i.subject for i in issues)
    assert any(i.check == "missing" and i.subject == "BETA revenue FY2024" for i in issues)


def test_amended_filing_with_same_value_is_not_a_restatement(fin_delt):
    store, _ = fin_delt
    row = {(r["metric"], r["fiscal_year"]): r for r in store.metric_rows("DELT")}[("revenue", 2025)]
    assert row["value"] == 1000 and row["form"] == "10-K/A" and row["accession"] == "0001000004-26-000020"
    assert row["restated"] == 0 and row["n_versions"] == 1
