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