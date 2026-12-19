import pytest

from datascout.embeddings import HashEmbedder
from datascout.ingest import ingest
from datascout.store import EmbedderMismatch, Store


def test_first_ingest_adds_everything(db_path, docs_dir):
    store = Store(db_path)
    rep = ingest(store, HashEmbedder(), docs_dir)
    assert len(rep.added) == 8 and not rep.updated and not rep.failed
    assert rep.chunks_embedded >= 8
    assert store.stats()["documents"] == 8


def test_second_ingest_is_a_noop(indexed):
    store, emb, docs = indexed
    rep = ingest(store, emb, docs)
    assert len(rep.unchanged) == 8
    assert rep.chunks_embedded == 0  # no embedding work at all


def test_changed_file_is_reprocessed_alone(indexed):
    store, emb, docs = indexed
    f = docs / "dbt_testing.md"
    f.write_text(f.read_text() + "\n\n## New section\n\nExtra material about snapshots in dbt.\n")
    rep = ingest(store, emb, docs)
    assert rep.updated == ["dbt_testing.md"]
    assert len(rep.unchanged) == 7


def test_changing_chunk_config_reprocesses_documents(indexed):
    store, emb, docs = indexed
    rep = ingest(store, emb, docs, max_chars=500)
    assert len(rep.updated) == 8


def test_prune_removes_deleted_files_and_their_chunks(indexed):
    store, emb, docs = indexed
    (docs / "iceberg_tables.md").unlink()
    rep = ingest(store, emb, docs, prune=True)
    assert rep.removed == ["iceberg_tables.md"]
    assert store.get_document("iceberg_tables.md") is None
    assert store.bm25("iceberg manifest snapshots", 5) == []  # FTS rows removed too


def test_bad_file_does_not_abort_the_run(db_path, docs_dir):
    (docs_dir / "empty.md").write_text("   \n")
    rep = ingest(Store(db_path), HashEmbedder(), docs_dir)
    assert "empty.md" in rep.failed
    assert len(rep.added) == 8


def test_embedder_mismatch_is_rejected_then_rebuild_works(indexed):
    store, emb, docs = indexed
    other = HashEmbedder(dim=128)
    with pytest.raises(EmbedderMismatch):
        ingest(store, other, docs)
    rep = ingest(store, other, docs, rebuild=True)
    assert len(rep.added) == 8


def test_pdf_ingest(db_path, tmp_path):
    from reportlab.pdfgen import canvas

    d = tmp_path / "pdfs"
    d.mkdir()
    c = canvas.Canvas(str(d / "report.pdf"))
    c.drawString(72, 720, "Quarterly report about warehouse throughput and latency.")
    c.save()
    store = Store(db_path)
    rep = ingest(store, HashEmbedder(), d)
    assert rep.added == ["report.pdf"]
    assert "warehouse" in store.get_document("report.pdf")["body"]
