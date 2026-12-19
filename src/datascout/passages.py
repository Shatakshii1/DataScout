"""Passage-level retrieval evaluation and duplicate diagnostics."""

import json
from collections import defaultdict
from pathlib import Path

from .config import get_settings
from .embeddings import get_embedder
from .retrieval import Retriever
from .store import Store


def normalize(text):
    """Normalize whitespace and capitalization."""

    return " ".join(text.casefold().split())


def audit(store):
    """Detect duplicate chunks and repeated prefixes."""

    groups = defaultdict(list)
    repeated = []

    with store._tx() as conn:
        rows = conn.execute(
            "SELECT id, doc_id, text FROM chunks ORDER BY id"
        )

        for row in rows:
            key = normalize(row["text"])
            ref = [row["doc_id"], row["id"]]

            groups[key].append(ref)

            # Detect repeated text near the beginning of a chunk.
            if len(key) >= 100 and key.find(
                key[:50], 50, 300
            ) >= 0:
                repeated.append(ref)

    return {
        "chunks": sum(map(len, groups.values())),
        "exact_duplicate_groups": [
            group for group in groups.values()
            if len(group) > 1
        ],
        "possible_repeated_prefixes": repeated
    }


def evaluate_passages(retriever, rows):
    """Compare BM25, vector and hybrid passage retrieval."""

    if not rows:
        raise ValueError("No development questions")

    report = {
        "audit": audit(retriever.store),
        "modes": {}
    }

    seen = set()

    # Validate evaluation questions before benchmarking.
    for row in rows:

        if (
            row.get("split") != "dev"
            or row["id"] in seen
            or not row["question"].strip()
        ):
            raise ValueError(
                "Use unique development questions only"
            )

        seen.add(row["id"])

        anchor = normalize(row["anchor"])

        if len(anchor) < 25:
            raise ValueError(
                "Evidence phrase must contain at least 25 characters"
            )

        with retriever.store._tx() as conn:
            chunks = conn.execute(
                "SELECT text FROM chunks WHERE doc_id=?",
                (row["doc_id"],)
            )

            if not any(
                anchor in normalize(chunk[0])
                for chunk in chunks
            ):
                raise ValueError(
                    f"{row['id']}: evidence missing from indexed "
                    "chunks. Check file, text and boundaries."
                )

    for mode in ("bm25", "vector", "hybrid"):

        cases = []

        for row in rows:

            hits = retriever.search(
                row["question"],
                mode=mode,
                k=5,
                filters=row.get("filters")
            )

            rank = next(
                (
                    i
                    for i, hit in enumerate(hits, 1)
                    if hit.doc_id == row["doc_id"]
                    and normalize(row["anchor"])
                    in normalize(hit.text)
                ),
                None
            )

            error = None

            if rank is None:

                if any(
                    hit.doc_id == row["doc_id"]
                    for hit in hits
                ):
                    error = "wrong_passage"

                else:
                    error = "document_missed"

            cases.append(
                {
                    "id": row["id"],
                    "rank": rank,
                    "error": error,
                    "hits": [
                        hit.to_dict()
                        for hit in hits
                    ]
                }
            )

        ranks = [case["rank"] for case in cases]

        summary = {
            f"hit@{k}": sum(
                bool(rank and rank <= k)
                for rank in ranks
            ) / len(rows)
            for k in (1, 3, 5)
        }

        summary["mrr@5"] = sum(
            1 / rank if rank else 0
            for rank in ranks
        ) / len(rows)

        report["modes"][mode] = {
            "summary": summary,
            "cases": cases
        }

    return report


def run(args):
    """Run evaluation and save a JSON report."""

    settings = get_settings()

    if not Path(settings.db_path).is_file():
        raise SystemExit(
            "No database found. Check DATASCOUT_DB "
            "and ingest filings first."
        )

    store = Store(settings.db_path)

    if args.audit_only:

        report = {
            "audit": audit(store)
        }

    else:

        rows = [
            json.loads(line)
            for line in Path(args.questions).read_text(
                encoding="utf-8-sig"
            ).splitlines()
            if line.strip()
        ]

        engine = Retriever(
            store,
            get_embedder(
                settings.embed_backend,
                settings.embed_model
            )
        )

        report = evaluate_passages(engine, rows)
        report["questions"] = rows

        for name, result in report["modes"].items():
            print(name, result["summary"])

    report["index"] = store.stats()
    report["database"] = str(settings.db_path)

    out = Path(args.out)

    out.parent.mkdir(
        exist_ok=True,
        parents=True
    )

    out.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf8"
    )

    print(
        "Audit:",
        {
            key: len(value)
            if isinstance(value, list)
            else value
            for key, value in report["audit"].items()
        }
    )

    print("Report:", out)


def register(sub):
    """Register the passages CLI command."""

    parser = sub.add_parser(
        "passages",
        help="Audit chunks and evaluate passage retrieval"
    )

    parser.add_argument(
        "--questions",
        default="eval/passages_dev.jsonl"
    )

    parser.add_argument(
        "--out",
        default="reports/passages.json"
    )

    parser.add_argument(
        "--audit-only",
        action="store_true"
    )

    parser.set_defaults(fn=run)