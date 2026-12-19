import json

from sec_fixtures import tenk_html

from datascout.embeddings import HashEmbedder
from datascout.evaluate import evaluate, resolve_rows
from datascout.filings import build_section_docs, html_to_text, list_10k_filings, split_items
from datascout.ingest import ingest
from datascout.retrieval import Retriever


def test_html_to_text_drops_hidden_ixbrl_and_styles_and_joins_cells():
    text = html_to_text(tenk_html("ACME", "x", "y"))
    assert "HIDDEN_JUNK_TOKEN" not in text and "color:red" not in text
    assert "Item 1A. | Risk Factors | 4" in text


def test_split_items_skips_table_of_contents_and_midline_cross_references():
    items = split_items(html_to_text(tenk_html("ACME", "better yields", "Export limits.")))
    assert set(items) == {"1", "1A", "7", "7A"}
    assert "better yields" in items["7"] and "Export limits." in items["1A"]
    assert "Supply chain concentration" in items["1A"]
    assert "Item 1B" not in items["1A"] and "Unresolved Staff Comments" not in items["1A"]
    assert len(items["7"]) > 500                                  # the real section, not the 1-line TOC entry


def test_split_items_handles_missing_item():
    items = split_items(html_to_text(tenk_html("ACME", "x", "y", include_7a=False)))
    assert "7A" not in items and "7" in items


def test_list_10k_filings_ignores_other_forms():
    from sec_fixtures import ACME_FILINGS, submissions
    refs = list_10k_filings(submissions(1000001, ACME_FILINGS))
    assert [r.form for r in refs] == ["10-K"] * 3


def build_all(fin, tmp_path):
    store, client, _ = fin
    out = tmp_path / "filings"
    written = build_section_docs(client, store, "ACME", (2023, 2025), out) + build_section_docs(client, store, "BETA", (2023, 2025), out)
    return store, out, written


def test_build_section_docs_writes_markdown_and_metadata(fin, tmp_path):
    store, out, written = build_all(fin, tmp_path)
    assert "ACME/FY2025/10-K_item-7.md" in written and "BETA/FY2025/10-K_item-1A.md" in written
    meta = json.loads((out / "ACME/FY2024/10-K_item-1A.md.meta.json").read_text())
    assert meta["ticker"] == "ACME" and meta["fiscal_year"] == 2024 and meta["item"] == "1A"
    assert meta["source_url"].endswith("/000100000124000010/")
    # FY2023 filing has no Item 7A: reported as a warning, not silently skipped
    warns = [s for s in store.recent_steps(20) if s["status"] == "warn"]
    assert any("ACME FY2023 item 7A" in s["subject"] for s in warns)
    assert "ACME/FY2023/10-K_item-7A.md" not in written


def test_filtered_search_is_prefiltered_not_postfiltered(fin, tmp_path):
    store, out, _ = build_all(fin, tmp_path)
    emb = HashEmbedder()
    ingest(store, emb, out)
    r = Retriever(store, emb)
    unfiltered = r.search("research and development expense changed because", k=3, mode="bm25")
    assert {h.doc_id.split("/")[0] for h in unfiltered} >= {"ACME"}
    # BETA has far fewer docs; a post-filter on the top-30 would be at risk, a pre-filter always finds them
    beta = r.search("research and development expense changed because", k=3, filters={"ticker": "BETA", "item": "7"})
    assert beta and {h.meta["ticker"] for h in beta} == {"BETA"} and {h.meta["item"] for h in beta} == {"7"}
    only = r.search("risk", k=10, filters={"ticker": "ACME", "fiscal_year": 2024, "item": ["1A"]})
    assert {h.doc_id for h in only} == {"ACME/FY2024/10-K_item-1A.md"}
    assert r.search("risk", filters={"ticker": "NOPE"}) == []
    for mode in ("vector", "hybrid"):
        hits = r.search("cybersecurity incidents", k=5, mode=mode, filters={"ticker": "BETA"})
        assert hits and all(h.meta["ticker"] == "BETA" for h in hits)


def test_filter_validation_rejects_unknown_keys(fin):
    import pytest
    store, _, _ = fin
    with pytest.raises(ValueError, match="Unsupported filter"):
        store.doc_ids_matching({"1=1; --": "x"})


def test_relevant_meta_resolves_docs_and_eval_runs(fin, tmp_path):
    store, out, _ = build_all(fin, tmp_path)
    emb = HashEmbedder()
    ingest(store, emb, out)
    r = Retriever(store, emb)
    golden = [
        {"question": "Why did research and development expense change?", "relevant_meta": {"ticker": "ACME", "item": "7"}},
        {"question": "What did revenue grow to?", "category": "sql"},                        # no text gold: skipped
    ]
    rows = resolve_rows(r, golden)
    assert len(rows) == 1 and len(rows[0]["relevant_docs"]) == 3
    res = evaluate(r, golden)
    assert res["bm25"]["recall@5"] == 1.0


def test_ingest_is_incremental_with_metadata_changes(fin, tmp_path):
    store, out, _ = build_all(fin, tmp_path)
    emb = HashEmbedder()
    assert not ingest(store, emb, out).failed
    assert ingest(store, emb, out).chunks_embedded == 0
    p = out / "ACME/FY2024/10-K_item-1A.md.meta.json"
    meta = json.loads(p.read_text())
    meta["filed"] = "2024-03-02"
    p.write_text(json.dumps(meta))
    assert ingest(store, emb, out).updated == ["ACME/FY2024/10-K_item-1A.md"]   # metadata change triggers reprocessing


# ---- amended filings (modeled on AMD's FY2025 10-K/A, which re-filed the whole report to fix its MD&A) ---------------
def test_amendment_supplies_the_text_and_is_recorded_as_the_source(fin_delt, tmp_path):
    store, client = fin_delt
    out = tmp_path / "delt"
    written = build_section_docs(client, store, "DELT", (2024, 2025), out)
    fy25 = json.loads((out / "DELT/FY2025/10-K_item-7.md.meta.json").read_text())
    assert fy25["form"] == "10-K/A" and fy25["accession"] == "0001000004-26-000020"
    body = (out / "DELT/FY2025/10-K_item-7.md").read_text()
    assert "unit shipments increased 15 percent and ASP increased 31 percent" in body     # corrected wording
    assert "ASP increased 15 percent and unit shipments" not in body                       # transposed original is gone
    assert "DELT/FY2025/10-K_item-1A.md" in written


def test_part_iii_only_amendment_does_not_replace_the_original(fin_delt, tmp_path):
    store, client = fin_delt
    out = tmp_path / "delt"
    build_section_docs(client, store, "DELT", (2024, 2025), out)
    fy24 = json.loads((out / "DELT/FY2024/10-K_item-7.md.meta.json").read_text())
    assert fy24["form"] == "10-K" and fy24["accession"] == "0001000004-25-000010"
    assert "platform investment in the prior year" in (out / "DELT/FY2024/10-K_item-7.md").read_text()
    assert not [s for s in store.recent_steps(50) if s["status"] == "warn"]          # nothing was lost, so no warning


def test_amendment_text_is_searchable_through_form_filter(fin_delt, tmp_path):
    store, client = fin_delt
    out = tmp_path / "delt"
    build_section_docs(client, store, "DELT", (2024, 2025), out)
    emb = HashEmbedder()
    ingest(store, emb, out)
    hits = Retriever(store, emb).search("unit shipments ASP", k=3, filters={"ticker": "DELT", "form": ["10-K", "10-K/A"], "fiscal_year": 2025})
    assert hits and hits[0].meta["form"] == "10-K/A"
