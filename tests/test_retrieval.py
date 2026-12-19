from datascout.evaluate import evaluate, load_golden, to_markdown
from datascout.retrieval import Retriever, rrf


def test_rrf_rewards_agreement():
    scores = rrf([[1, 2, 3], [3, 2, 4]])
    assert scores[2] > scores[1] and scores[2] > scores[4]
    assert max(scores, key=scores.get) in (2, 3)


def test_bm25_finds_exact_terms(indexed):
    store, emb, _ = indexed
    hits = Retriever(store, emb).search("idempotent producer sequence number", k=3, mode="bm25")
    assert hits[0].doc_id == "kafka_delivery_semantics.md"


def test_hybrid_returns_ranks_and_respects_k(indexed):
    store, emb, _ = indexed
    hits = Retriever(store, emb).search("dead letter queue replay", k=4)
    assert len(hits) == 4
    assert hits[0].doc_id == "dead_letter_queues.md"
    assert hits[0].ranks  # provenance of the ranking is recorded


def test_max_per_doc_diversifies(indexed):
    store, emb, _ = indexed
    hits = Retriever(store, emb).search("data pipeline", k=8, max_per_doc=1)
    assert len({h.doc_id for h in hits}) == len(hits)


def test_empty_and_symbol_queries_do_not_crash(indexed):
    store, emb, _ = indexed
    r = Retriever(store, emb)
    assert r.search("   ") == []
    assert isinstance(r.search('"AND" OR NOT * ) (', mode="bm25"), list)


def test_eval_harness_on_sample_corpus(indexed):
    from pathlib import Path
    store, emb, _ = indexed
    golden = load_golden(Path(__file__).resolve().parents[1] / "eval" / "golden.jsonl")
    res = evaluate(Retriever(store, emb), golden)
    assert set(res) == {"bm25", "vector", "hybrid"}
    for m in res.values():
        assert 0.0 <= m["mrr"] <= 1.0 and m["recall@1"] <= m["recall@3"] <= m["recall@5"]
    # sanity floor for lexical retrieval on this corpus (hash embedder is NOT semantic, so we only gate bm25/hybrid)
    assert res["bm25"]["recall@5"] >= 0.7
    assert res["hybrid"]["recall@5"] >= 0.7
    assert "| hybrid |" in to_markdown(res, len(golden), emb.name)
