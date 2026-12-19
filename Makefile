.PHONY: install test ingest eval serve chat
install:
	pip install -e ".[local-embeddings,pdf,dev]"
test:
	DATASCOUT_EMBEDDER=hash pytest -q
ingest:
	datascout ingest data/sample_docs
eval:
	datascout eval --out eval/results.md
serve:
	datascout serve
chat:
	datascout chat
