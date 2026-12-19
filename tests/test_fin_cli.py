import pytest

from datascout.cli import main


def test_fin_check_fails_with_exit_1_when_data_is_missing(fin, capsys):
    with pytest.raises(SystemExit) as e:
        main(["fin", "check", "--tickers", "ACME", "BETA", "GAMA", "--fy-start", "2023", "--fy-end", "2025"])
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "GAMA revenue FY2024" in out and "missing" in out and "3 error(s)" in out


def test_fin_check_passes_for_clean_companies(fin, capsys):
    main(["fin", "check", "--tickers", "ACME", "BETA", "--fy-start", "2023", "--fy-end", "2025", "-v"])
    out = capsys.readouterr().out
    assert "0 error(s)" in out and "restated" in out       # restatement is surfaced as info, not hidden


def test_fin_show_prints_values_yoy_and_restatement_marker(fin, capsys):
    main(["fin", "show", "ACME", "--metric", "rd_expense", "--fy-start", "2023", "--fy-end", "2025"])
    out = capsys.readouterr().out
    assert "FY2025 2024-01-29..2025-02-02" in out and "+26.5%" in out and "RESTATED" in out


def test_fin_rebuild_and_steps(fin, capsys):
    main(["fin", "rebuild", "--tickers", "ACME"])
    assert "ACME:" in capsys.readouterr().out
    main(["fin", "steps", "-n", "5"])
    assert "pull_facts" in capsys.readouterr().out


def test_pull_refuses_to_run_without_contact_info_in_user_agent(db_path, monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(SystemExit) as e:
        main(["fin", "pull", "--tickers", "ACME"])
    assert "SEC_USER_AGENT" in str(e.value)


def test_search_command_accepts_metadata_filters(fin, tmp_path, capsys):
    from datascout.filings import build_section_docs
    from datascout.ingest import ingest
    from datascout.embeddings import HashEmbedder
    store, client, _ = fin
    out = tmp_path / "f"
    build_section_docs(client, store, "BETA", (2023, 2025), out)
    ingest(store, HashEmbedder(), out)
    main(["search", "cybersecurity incidents", "--ticker", "beta", "--fy", "2025", "--item", "1A", "-k", "2"])
    printed = capsys.readouterr().out
    assert "BETA/FY2025/10-K_item-1A.md" in printed
