# DataScout v3.0 | New questions on the existing corpus

Use the repository root and the installed DataScout virtual environment. Keep the questions out of prompt tuning. The new prompts share the same companies, underlying facts and some question types with v2. This tests new questions within the existing domain. It does not test unfamiliar issuers.

## Protocol

1. Set `$env:DATASCOUT_DB = "datascout_phase_f.db"`. Run `.\.venv\Scripts\python.exe eval\v3\benchmark.py check`. This reads the local data, verifies the expected fingerprint and compares all 27 amounts and dates. Keyword checks only establish that a candidate term occurs in an indexed document.
2. Before any live request, confirm the model, code and available quota. Run the same command with `freeze` instead of `check`. Commit the v3 files including split.lock.json. Keep the source fixed. Record the commit and working tree status.
3. Only when ready, replace `check` with `final`. This sends live requests for all 30 prompts. It sets benchmark version 3.0 inside this process and runs the existing test CLI with separate files in eval/runs/v3. It skips the separate retrieval benchmark. Agent tools remain available. The launcher blocks another attempt when run metadata or a test log exists. A long quota interruption can abort the evaluation. Preserve and disclose any incomplete attempt. No test checkpoint resume is provided.
4. Report the first completed run, its interval, completion rate, provider failures and conditional pass rate separately from v2. Count provider failures in the strict denominator of 30. Never tune against the results and repeat as if unseen.

## Scoring and scope

10 structured, 8 text, 6 combined and 6 abstention prompts. All 30 are test-only. The original grader checks numeric matches, grounding, required tools, citations, alternative keywords and abstention where applicable. A keyword match does not check every requested fact, causal explanation, correct assignment of numbers to companies or citation support. The rubric fields describe optional semantic review and do not affect scoring. The default test CLI reports aggregates only. Do not claim human review from these checks.

The 27 USD-million reference records retain web_sourced status. The source URLs point to each issuer's comparative FY2025 10-K income statement for FY2023 through FY2025. Values match the supplied AI-assisted SEC audit. These records are separate from v2. No credentials, database, results or pre-existing lock are distributed.
