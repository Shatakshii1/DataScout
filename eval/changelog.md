# Evaluation Changelog

This document tracks benchmark revisions, grading changes,
and experimental methodology for DataScout.

## v2.0 — 2026-12-19

### Benchmark corrections

- q02, q04, q07, q14, q15, q16 and q17 now accept
  target-year financial retrieval because the financial
  tool automatically returns prior-year values and
  year-over-year changes.
- q04 requires only the percentage change explicitly
  requested by the question.
- q17 accepts separate company-specific filing searches
  as well as a combined search.
- q21 replaces an incorrectly labeled unavailable
  historical metric with a quarterly metric unavailable
  from the annual-only financial database.

### Evaluation integrity

- Preserved the original benchmark and reference data.
- Retained 14 development and 8 held-out questions.
- No held-out model evaluations were performed during
  benchmark revision.
- Development results remain associated with their
  original benchmark versions.

## v1.0 — 2026-12-18

### Original benchmark

- 22 financial research questions.
- 14 development questions.
- 8 held-out questions.
- 27 financial reference values.

### Development experiments

| Experiment | Passed | Strict pass rate |
|---|---:|---:|
| Initial live agent | 2/14 | 14.3% |
| Offline grader correction | 5/14 | 35.7% |
| Subsequent live agent | 9/14 | 64.3% |

### Grader corrections

- Normalized Unicode hyphens and non-breaking spaces.
- Corrected financial unit parsing for billion-dollar
  abbreviations.
- Regraded saved responses without additional inference.

### Limitations

- Small development sample.
- Single live run per evaluated configuration.
- Financial references pending manual source verification.
- Historical runs lack complete configuration metadata.
- Development scores are exploratory and do not establish
  independent generalization performance.

### Version control

Baseline source commit: 2b2b85d, created after the
initial experiments.

## 2026-12-21 — Provider reliability update

The first held-out evaluation attempt terminated during
question 1 of 8 because Groq returned a response containing
neither usable text nor tool calls.

- Run ID: 20261221-184035_test_e5bbcf5a
- Commit: fd13c63
- Completed questions: 0
- Aggregate evaluation results: None

Added one bounded retry for empty model responses,
response diagnostics, and cumulative retry token accounting.
Improved rate-limit duration parsing.

The model, system prompt, completion token budget, benchmark,
grading criteria, and financial dataset remain unchanged.

The three completed development trials used the previous
provider implementation. The held-out evaluation will use
the updated implementation.

No held-out answers were used to tune the agent.

## 2026-12-21 — Evaluation failure handling

Three held-out evaluation attempts terminated during the
first question before producing any aggregate scores.

| Attempt | Run ID | Failure |
|---------|--------|---------|
| 1 | 20261221-184035_test_e5bbcf5a | Empty model response |
| 2 | 20261221-184936_test_470db3ab | Output parsing failure |
| 3 | 20261221-225236_test_0bbdb9cd | Output parsing failure |

A diagnostic experiment on development question q07
completed successfully in all three repetitions.
The original failure could not be reproduced on that example.

### Recovery policy

- Allow two shared retries for empty or unparseable responses.
- Count exhausted generation retries as provider failures.
- Continue evaluating subsequent questions.
- Include provider failures in strict pass rate.
- Report completion rate and conditional pass rate separately.
- Propagate unexpected programming and configuration errors.

The model, prompt, token budget, dataset, benchmark and
grading criteria remain unchanged.

Development results were obtained before this recovery update.