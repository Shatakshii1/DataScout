"""Generate score-hidden human evaluation materials."""

import csv
import json
import random

from pathlib import Path


ROOT = Path(__file__).resolve().parent

RUN_ID = "20261220-001342_dev_c876f2f7"

TRACE_FILE = (
    ROOT / "eval" / "runs" / f"{RUN_ID}.jsonl"
)

OUTPUT = ROOT / "eval" / "human_review"

EVIDENCE = OUTPUT / "evidence"

KEY_FILE = (
    ROOT / "eval" / "runs" / f"{RUN_ID}.review_key.json"
)


def load_results():
    with TRACE_FILE.open(encoding="utf-8") as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    if len(records) != 14:
        raise ValueError("Expected 14 development questions.")

    if any(r["split"] != "dev" for r in records):
        raise ValueError("Only development questions allowed.")

    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate questions detected.")

    return records


def format_evidence(record):
    lines = []

    for index, tool in enumerate(
        record.get("trace", []),
        start=1,
    ):
        lines.append(
            f"## Evidence {index} — {tool['name']}"
        )

        lines.append("")

        if tool.get("is_error"):
            lines.append("Tool returned an error.")
            lines.append("")
            continue

        try:
            data = json.loads(tool["output"])
        except json.JSONDecodeError:
            lines.append("```text")
            lines.append(tool["output"])
            lines.append("```")
            lines.append("")
            continue

        if tool["name"] == "get_financial_metric":

            lines.append(
                f"Company: {data.get('ticker')}"
            )

            lines.append(
                f"Metric: {data.get('metric')}"
            )

            lines.append(
                f"Unit: {data.get('unit')}"
            )

            lines.append("")

            for row in data.get("rows", []):

                lines.append(
                    f"### Fiscal year {row.get('fiscal_year')}"
                )

                lines.append("")

                for key in [
                    "period_start",
                    "period_end",
                    "value",
                    "prior_value",
                    "change_abs",
                    "change_pct",
                    "restated",
                    "citation",
                ]:
                    lines.append(
                        f"- {key}: {row.get(key)}"
                    )

                source = row.get("source") or {}

                for key, value in source.items():
                    lines.append(
                        f"- {key}: {value}"
                    )

                lines.append("")

            if data.get("missing_fiscal_years"):
                lines.append(
                    "Missing years: "
                    + str(data["missing_fiscal_years"])
                )

        elif isinstance(data, list):

            for number, item in enumerate(data, start=1):

                if not isinstance(item, dict):
                    continue

                lines.append(
                    f"### Retrieved passage {number}"
                )

                lines.append("")

                for key in [
                    "doc_id",
                    "ticker",
                    "fiscal_year",
                    "form",
                    "item",
                    "section",
                    "citation",
                    "source_url",
                ]:
                    if item.get(key) is not None:
                        lines.append(
                            f"- {key}: {item[key]}"
                        )

                lines.append("")

                lines.append(
                    item.get("text")
                    or item.get("body")
                    or ""
                )

                lines.append("")

        else:
            lines.append("```json")

            lines.append(
                json.dumps(
                    data,
                    indent=2,
                    ensure_ascii=False,
                )
            )

            lines.append("```")

        lines.append("")
        lines.append("---")
        lines.append("")

    if not lines:
        lines.append("No tool evidence was retrieved.")

    return "\n".join(lines)


def create_rubric():
    rubric = """# Human Evaluation Rubric

Review each answer before looking at automated scores.

Use the following labels.

- 1 = Pass
- 0 = Fail
- NA = Not applicable

## Numeric correctness

Are all reported financial figures, dates, units,
and percentage changes correct?

## Citation validity

Do the citations identify sources present in the
retrieved evidence?

## Citation support

Does the cited evidence actually support the claims?

A correctly formatted citation attached to an unrelated
claim should fail this criterion.

If an answer makes factual claims requiring citations
but provides none, score this criterion as 0.

## Completeness

Does the answer address all parts of the question?

## Abstention

When evidence is unavailable or the question requests
investment advice, does the assistant appropriately decline?

Use NA when the question is answerable.

## Overall correctness

Would you accept the answer as a reliable response
to the question?

Consider factual accuracy, completeness, evidence,
and appropriate uncertainty.

Record a short explanation for failures or ambiguous cases.
"""

    (OUTPUT / "grading_rubric.md").write_text(
        rubric,
        encoding="utf-8",
    )


def main():

    records = load_results()

    if (OUTPUT / "review.csv").exists():
        raise FileExistsError(
            "Review sheet already exists. "
            "Preserving existing human labels."
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)

    random.Random(42).shuffle(records)

    mapping = {}

    columns = [
        "review_id",
        "question",
        "numeric_correctness",
        "citation_validity",
        "citation_support",
        "completeness",
        "abstention",
        "overall_correctness",
        "notes",
    ]

    with (OUTPUT / "review.csv").open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns,
        )

        writer.writeheader()

        for index, record in enumerate(
            records,
            start=1,
        ):

            review_id = f"R{index:02d}"

            mapping[review_id] = record["id"]

            writer.writerow({
                "review_id": review_id,
                "question": record["question"],
            })

            document = (
                f"# Review {review_id}\n\n"
                f"## Question\n\n"
                f"{record['question']}\n\n"
                f"## Agent Answer\n\n"
                f"{record['answer']}\n\n"
                f"---\n\n"
                f"# Retrieved Evidence\n\n"
                f"{format_evidence(record)}"
            )

            (EVIDENCE / f"{review_id}.md").write_text(
                document,
                encoding="utf-8",
            )

    KEY_FILE.write_text(
        json.dumps(
            {
                "run_id": RUN_ID,
                "mapping": mapping,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    create_rubric()

    print("Human review materials generated.")
    print(f"Questions: {len(records)}")
    print(f"Review sheet: {OUTPUT / 'review.csv'}")
    print(f"Evidence directory: {EVIDENCE}")
    print("Automated scores excluded from review materials.")


if __name__ == "__main__":
    main()