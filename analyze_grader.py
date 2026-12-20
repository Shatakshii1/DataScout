"""Compare LLM-assisted manual reviews with automated grading."""

import json
from pathlib import Path

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parent

RUN_ID = "20261220-001342_dev_c876f2f7"

REVIEW_FILE = (
    ROOT / "eval" / "human_review" / "review.csv.xlsx"
)

TRACE_FILE = (
    ROOT / "eval" / "runs" / f"{RUN_ID}.jsonl"
)

KEY_FILE = (
    ROOT / "eval" / "runs" / f"{RUN_ID}.review_key.json"
)

REPORT_DIR = ROOT / "reports"


def safe_divide(a, b):
    return a / b if b else None


def load_reviews():
    workbook = load_workbook(
        REVIEW_FILE,
        data_only=True,
    )

    sheet = workbook.active

    rows = sheet.iter_rows(values_only=True)
    headers = next(rows)

    reviews = {}

    for values in rows:
        record = dict(zip(headers, values))

        review_id = record.get("review_id")

        if not review_id:
            continue

        if review_id in reviews:
            raise ValueError("Duplicate review ID")

        reviews[review_id] = record

    workbook.close()

    return reviews


def load_results():
    with TRACE_FILE.open(encoding="utf-8") as f:
        rows = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    results = {row["id"]: row for row in rows}

    if len(results) != len(rows):
        raise ValueError("Duplicate evaluation IDs")

    return results


def component_scores(reviews):
    columns = [
        "numeric_correctness",
        "citation_validity",
        "citation_support",
        "completeness",
        "abstention",
        "quote_verbatim",
        "overall_correctness",
    ]

    scores = {}

    for column in columns:
        values = []

        for record in reviews.values():
            value = record[column]

            if str(value).strip().upper() == "NA":
                continue

            if str(value).strip() not in {"0", "1"}:
                raise ValueError(
                    f"Invalid grade in {column}: {value}"
                )

            values.append(int(value))

        scores[column] = {
            "passed": sum(values),
            "applicable": len(values),
            "rate": safe_divide(sum(values), len(values)),
        }

    return scores


def main():
    reviews = load_reviews()
    results = load_results()

    key = json.loads(
        KEY_FILE.read_text(encoding="utf-8")
    )

    mapping = key["mapping"]

    if key["run_id"] != RUN_ID:
        raise ValueError("Review key belongs to another run.")

    if set(reviews) != set(mapping):
        raise ValueError("Review IDs do not match.")

    if (
        set(mapping.values()) != set(results)
        or len(mapping) != len(results)
    ):
        raise ValueError("Evaluation mapping mismatch.")

    scores = component_scores(reviews)

    tp = tn = fp = fn = 0

    comparisons = []

    for review_id, review in reviews.items():

        question_id = mapping[review_id]
        result = results[question_id]

        if review["question"].strip() != result["question"].strip():
            raise ValueError(
                f"Question mismatch for {review_id}"
            )

        human = int(review["overall_correctness"])
        automated = int(result["passed"])

        if human == 1 and automated == 1:
            tp += 1
            classification = "TP"

        elif human == 0 and automated == 0:
            tn += 1
            classification = "TN"

        elif human == 0 and automated == 1:
            fp += 1
            classification = "FP"

        else:
            fn += 1
            classification = "FN"

        comparisons.append({
            "review_id": review_id,
            "question_id": question_id,
            "human_assisted": human,
            "automated": automated,
            "classification": classification,
        })

    n = tp + tn + fp + fn

    agreement = (tp + tn) / n

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn,
    )

    expected_agreement = (
        (tp + fp) * (tp + fn)
        + (tn + fn) * (tn + fp)
    ) / (n * n)

    kappa = safe_divide(
        agreement - expected_agreement,
        1 - expected_agreement,
    )

    report = {
        "run_id": RUN_ID,
        "evaluation_type": "LLM-assisted manual review",
        "sample_size": n,
        "human_acceptance": (tp + fn) / n,
        "automated_acceptance": (tp + fp) / n,
        "agreement": agreement,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cohens_kappa": kappa,
        "confusion_matrix": {
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
        },
        "component_scores": scores,
        "comparisons": comparisons,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output = REPORT_DIR / "grader_agreement.json"

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n===== GRADER AGREEMENT =====\n")

    print(f"Questions: {n}")
    print(f"Human-assisted acceptance: {(tp + fn)/n:.2%}")
    print(f"Automated acceptance: {(tp + fp)/n:.2%}")
    print(f"Agreement: {agreement:.2%}")

    for name, value in [
        ("Precision", precision),
        ("Recall", recall),
        ("F1", f1),
    ]:
        print(
            f"{name}: {value:.2%}"
            if value is not None
            else f"{name}: undefined"
        )

    print(
        f"Cohen's kappa: {kappa:.3f}"
        if kappa is not None
        else "Cohen's kappa: undefined"
    )

    print("\n===== CONFUSION MATRIX =====\n")

    print(f"TP: {tp}")
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")

    print("\n===== DISAGREEMENTS =====\n")

    for record in comparisons:
        if record["classification"] in {"FP", "FN"}:
            print(
                record["review_id"],
                record["question_id"],
                record["classification"],
            )

    print("\n===== COMPONENT RESULTS =====\n")

    for name, score in scores.items():
        print(
            f"{name}: "
            f"{score['passed']}/{score['applicable']}"
        )

    print(f"\nReport saved to {output}")


if __name__ == "__main__":
    main()