# DataScout: agentic RAG with an MCP server

Ask questions over your own documents. A Claude agent decides what to search, runs hybrid retrieval through an
**MCP server**, and answers with citations. Built like a data pipeline: incremental ingestion, a quality gate
(retrieval evals), observability, and tests/CI.

```mermaid
flowchart LR
    subgraph Ingestion pipeline
      F[md / txt / pdf files] --> P[parse + fingerprint]
      P -->|unchanged: skip| X((no work))
      P -->|new / changed| C[structure-aware chunking]
      C --> K[optional: Claude contextual blurb]
      K --> E[embed]
      E --> S[(SQLite: chunks + FTS5 BM25 + vectors)]
    end
    subgraph Serving
      S --> R[hybrid retrieval: BM25 + vectors -> RRF]
      R --> M[MCP server: search_documents, get_document, ...]
    end
    M <-->|stdio| A[Agent loop: Claude tool use]
    M <-->|stdio| D[Claude Desktop / Claude Code]
    A --> L[(agent_runs log: tokens, latency, tools)]
    G[golden questions] --> V[eval: recall@k, MRR] --> R
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate     # use a fresh venv (see note on versions below)
make install                                           # installs with local embeddings, PDF support, test deps
cp .env.example .env                                   # add your ANTHROPIC_API_KEY

datascout ingest data/sample_docs                      # run it twice: second run does zero work
datascout search "how do I avoid duplicates on producer retries"
datascout eval --out eval/results.md                   # bm25 vs vector vs hybrid
datascout ask "What is the difference between at-least-once and exactly-once, and how do I get safe results?"
datascout chat                                         # multi-turn
datascout runs                                         # tokens / latency / tool calls per question
make test                                              # 119 tests, no API key or network needed
```

Use your own documents: `datascout ingest ~/my_notes --prune`. Embeddings run locally (free). Only the agent and the
optional `--contextualize` flag call the Claude API.

## Use the MCP server from Claude Desktop / Claude Code

Claude Code (flag syntax can vary by version; check `claude mcp add --help`):
```bash
claude mcp add datascout --env DATASCOUT_DB=/abs/path/datascout.db --env DATASCOUT_EMBEDDER=fastembed \
  -- /abs/path/.venv/bin/python -m datascout.mcp_server
```
Claude Desktop (`claude_desktop_config.json`):
```json
{ "mcpServers": { "datascout": {
    "command": "/abs/path/.venv/bin/python",
    "args": ["-m", "datascout.mcp_server"],
    "env": { "DATASCOUT_DB": "/abs/path/datascout.db", "DATASCOUT_EMBEDDER": "fastembed" } } } }
```
Tools: `search_documents`, `get_document`, `list_documents`, `corpus_stats`. Resource: `doc://{doc_id}`. Prompt: `cited_answer`.

## Design decisions (the part to be able to explain)

| Decision | Why |
|---|---|
| **Fingerprint = content + chunking config**; unchanged docs are skipped | Ingestion is idempotent and cheap to re-run; changing chunk size re-processes docs instead of mixing old/new chunks. |
| **Embedder identity stored in the index**; mismatch fails loudly | Vectors from different models are not comparable. `--rebuild` re-embeds everything. |
| **Hybrid = BM25 + dense, merged with Reciprocal Rank Fusion** | BM25 nails exact identifiers, dense handles paraphrase; RRF merges ranks so no score normalization is needed. |
| **Structure-aware chunking** with section paths | Chunks never straddle headings; the path is embedded, BM25-indexed, and used in citations. |
| **Evals as a gate** (golden set, recall@k, MRR at document level) | Every retrieval change gets a number. This is how you justify chunk size, hybrid vs dense, contextual retrieval. |
| **Agent discovers tools over MCP** instead of hard-coding functions | Same server works in Claude Desktop, Claude Code, and our agent. |
| **Step budget, token accounting, per-run logging; tool errors returned to the model** | Agents fail in loops and cost money; this makes both visible and bounded. |
| **MCP subprocess gets an env allowlist** (no `ANTHROPIC_API_KEY`) | Least privilege: the tool server has no reason to hold your key. |
| **Retrieved text treated as untrusted** (system prompt + server instructions) | Prompt-injection defense-in-depth. A prompt is mitigation, not a guarantee. |
| **SQLite + FTS5 + numpy** | Zero infrastructure, exact search, easy to test. Fine to ~100k chunks. See roadmap for scale. |

## How this maps to the Anthropic course

| File | Course concept |
|---|---|
| `agent.py` (`messages` list resent every call) | Multi-turn conversations: the API is stateless |
| `agent.py` (`SYSTEM_PROMPT`) | System prompts |
| `agent.py` (tool loop, `tool_result`, `tool_choice`) | Tool use, agents vs workflows |
| `chunking.py`, `embeddings.py`, `retrieval.py` | RAG: chunking, embeddings, BM25, multi-index fusion |
| `ingest.py` (`make_contextualizer`) | Contextual retrieval, prompt caching |
| `mcp_server.py` | MCP: tools, resources, prompts |

Suggested reading order: `chunking.py` -> `embeddings.py` -> `store.py` -> `retrieval.py` -> `mcp_server.py` -> `agent.py`.

## Version note (this trips people up)

The `mcp` Python SDK 2.x renamed `FastMCP` to `MCPServer` (`from mcp.server.mcpserver import MCPServer`). Most tutorials,
and possibly the course's MCP module, use the older `from mcp.server.fastmcp import FastMCP`. If you follow a tutorial, the
concepts are identical; only the import and a few names change. The Anthropic course also pins `anthropic<1`: use a separate
venv for the course and for this project.

## Resume bullets (fill in YOUR measured numbers; do not publish numbers you didn't measure)

- Built an incremental document ingestion pipeline (fingerprinting, structure-aware chunking, embedding) that re-embeds only changed files; re-runs process **X%** fewer chunks.
- Implemented hybrid retrieval (BM25 + dense vectors, reciprocal rank fusion) and a golden-set evaluation harness; hybrid improved **recall@3 from X to Y** and **MRR from X to Y** over dense-only on **N** questions.
- Exposed retrieval as an **MCP server** (4 tools, resource templates, prompt) consumed by Claude Desktop and a custom Claude tool-use agent with step budgets, token/latency logging, and **119 automated tests** in CI.

## Honest limitations

- The sample eval set is tiny (22 questions) and meant as a smoke test. For real numbers build **50+ questions from your own corpus**, written the way users actually ask (paraphrased, not copied from the docs).
- `DATASCOUT_EMBEDDER=hash` is an offline test embedder, NOT semantic. Use `fastembed` for any quality measurement.
- Retrieval is document-level graded; there is no reranker, no query rewriting for follow-up questions, no streaming, no auth. Conversation history grows unbounded until `/reset`.
- The agent and contextualizer were unit-tested with a scripted fake model; run them once against the live API and read a few traces.

## Roadmap (each one is a good interview story)

1. Swap SQLite vectors for **Postgres + pgvector** (docker-compose), keep the same `Store` interface.
2. Add a **reranker** (cross-encoder or API) as a second stage; measure the lift with `datascout eval`.
3. Query rewriting for follow-ups ("what about the second one?") before retrieval.
4. Orchestrate ingestion with **Dagster** (partitioned assets, scheduled runs, freshness checks).
5. Streamlit chat UI with streaming; remote MCP over streamable HTTP with OAuth.
6. Chunk-level relevance labels and an LLM-as-judge for answer faithfulness.

---

# Financial research extension (SEC filings)

DataScout now answers questions that need **structured numbers and document text together**, for NVIDIA, AMD and
Microsoft (defaults), fiscal years 2023-2025, metrics: revenue, R&D expense, operating income.

> "How did NVIDIA's R&D spending change in fiscal 2025, and what reasons did the company give?"
> 1. `get_financial_metric` -> exact values, **period dates**, prior year, YoY change computed in SQL/Python, source filing
> 2. `search_filings` -> MD&A text filtered to that company + fiscal year + Item 7
> 3. The model writes the answer; numbers come from tool output only, text claims carry citations.

```mermaid
flowchart LR
    SEC[(SEC EDGAR)] -->|companyfacts JSON, cached + hashed| O[fact_observations<br/>append-only]
    O -->|resolution rule + fiscal-year labeling| M[financial_metrics<br/>derived, rebuildable]
    M --> Q[quality checks]
    SEC -->|10-K HTML| P[Item parser 1 / 1A / 7 / 7A] --> D[document index<br/>with metadata filters]
    M --> T1[MCP: get_financial_metric<br/>list_financial_coverage]
    D --> T2[MCP: search_filings / get_document]
    T1 & T2 --> A[Agent] --> ANS[answer + citations]
```

## Real-data workflow (run these in order)

```bash
datascout fin pull                  # 1. real SEC download (needs SEC_USER_AGENT in .env)
datascout fin check                 # 2. data-quality gate; read every error
datascout fin validate              # 3. compare the DB to eval/verified_values.csv (27 real figures, each with a source URL)
datascout fin filings && datascout ingest data/filings     # 4. 10-K text (original filings AND 10-K/A amendments)
datascout fin freeze                # 5. hash the test questions. Do this ONCE, after reviewing the questions
datascout fin eval                  # 6. iterate on the DEV split: retrieval with CIs + agent grading (needs ANTHROPIC_API_KEY)
datascout fin eval --split test --final    # 7. ONCE, at the very end
```

**Step 3 is the real-data validation.** `eval/verified_values.csv` holds the actual reported revenue, R&D and operating income
for NVDA, MSFT and AMD, fiscal 2023-2025, collected from SEC-hosted filings (AMD from the SEC's XBRL viewer of its 10-K, NVIDIA
and Microsoft revenue/operating income from SEC-filed earnings releases) plus company IR pages. Four rows come from
secondary sources (Microsoft R&D x3 from an aggregator; NVIDIA FY2025 R&D from an XBRL extraction of a later 10-K); they are
marked in `source_tier`. All rows start as `web_sourced`: open the 10-K, confirm, and change to `hand_verified`.
`validate` compares exact dollar values AND the period end date, so it also proves the fiscal-year labeling. If a row
fails, the detail column says whether to suspect the XBRL tag, a restatement, or the ground truth itself.

I could not run steps 1-7 (my sandbox cannot reach sec.gov, and I have no API key). Expect step 1-4 to surface real
problems: wrong or missing XBRL tags (`fin check` / `validate`), Item-splitter issues on real 10-K HTML (logged as warnings).

## How the evaluation works

| What | How it is measured | Automatic? |
|---|---|---|
| **Gold answers** | Not typed into questions: questions reference `verified_values.csv` by company/metric/year; gold values and percentage changes are computed from it. A test fails if any question references an unverified value. | yes |
| **Tool choice** | Right tool, right company/metric, year range covers the question (hard check). Filters on `search_filings` (fiscal year, Item) are a separate soft check. | yes |
| **Numeric accuracy** | Every gold number must appear in the answer, accepted if it is a correct rounding at the precision written ("$12.9 billion" matches 12,914M; "$13.2 billion" does not). | yes |
| **Grounding** | Every dollar amount and percentage in the answer must appear in what the tools returned. Catches invented numbers and model-side arithmetic. | yes |
| **Citation validity** | Each `[TICKER FYxxxx 10-K Item N]` and each accession number must point at evidence this run actually retrieved. | yes |
| **Citation support** (does the passage back the claim?) | Optional LLM judge (`--judge`), claim by claim. Imperfect itself: spot-check it. | needs API key |
| **Abstention** | Unanswerable questions must decline without invented numbers (and must not give investment advice for `q20`). Keyword heuristic: the weakest grader, read failures by hand. | yes |
| **Uncertainty** | Every rate has a 95% bootstrap CI; method comparisons are paired bootstraps. With ~20 questions, expect wide intervals; say so. | yes |

### The split is enforced, not just labeled
- `fin freeze` stores a SHA-256 of every test question. Editing, deleting, moving or adding a test question afterwards is an error, even on dev runs.
- Dev runs never include test rows. The test split needs a freeze AND `--final`, prints **aggregates only** (no per-question failures to debug against), and every run is appended to `eval/test_runs.jsonl` with a fingerprint of the source code. If the code changed between two test runs the tool tells you that you tuned on the test set.
- This cannot stop someone who reads the file and cheats; it makes honest mistakes loud and tuning visible.

### Known limits of this evaluation
- Retrieval relevance is document-level (company + year + Item), coarse, and the corpus is only ~36 documents: every method will find the right document, so expect no measurable difference between BM25, vector and hybrid until you add passage-level labels or more documents. The report prints this caution.
- Percent direction (up vs down) is not graded; numeric grading is by magnitude.
- 22 questions is a start, not a benchmark. Grow it (40-60+) in the dev split; test questions can only change by re-freezing.
- `must_mention_any` keyword rubrics are my guesses about what the filings contain; confirm them against the real text.

## Design decisions worth explaining in an interview

| Decision | Why |
|---|---|
| **Never trust SEC's `fy` field** | It is the fiscal year of the *filing*, so one 10-K stamps all three of its years with the same `fy`. We derive the fiscal year from the period end date + a per-company rule (`fin_config.FY_RULES`). |
| **Observations are append-only; metrics are derived** | History (restatements) is never lost, and changing a rule means `fin rebuild`, not a re-download. |
| **Resolution rule: best tag per *period*, then latest filing** | Handles companies that switched tags over time without holes, and picks the restated value while recording that it was restated. |
| **Annual = 350-380 day duration** | Accepts 52-week (364) and 53-week (371) years; rejects quarterly and year-to-date facts that share the same tags. |
| **No substitution of similar metrics** | Gaps are reported by `fin check` and exposed through `list_financial_coverage` / `missing_fiscal_years`, so the assistant can abstain. |
| **Arithmetic is done in code** | YoY change is computed in `metric_series`; the prompt forbids the model from doing math. |
| **Fixed, parameterized tools instead of text-to-SQL** | Safer, testable, explainable. Filters use an allow-listed key set and bound parameters. |
| **Metadata filters are applied *before* ranking** | Filtering the top-30 afterwards silently loses recall for selective filters (e.g. one company, one year). There is a test for this. |
| **Polite SEC client + raw-bytes provenance** | 2 req/s default, contact User-Agent, retry/backoff, on-disk cache. Every value traces to a stored raw response with a sha256 (`raw_files`). |
| **Fixture tests AND a live run** | Fixtures prove the logic; only your live run proves the SEC integration. Both matter. |

## What is and is not verified

- **Verified (119 automated tests):** fact extraction, tag-switch and restatement handling, 53-week years, fiscal-year labeling, quality checks, cache/rate-limit/retry behavior, Item splitting on synthetic 10-K HTML, filtered retrieval, all MCP tools over a real stdio server, the agent loop with a scripted model.
- **Not verified:** the pipeline against the real SEC (the *ground truth* is real; the pipeline has never touched live SEC data) (so: the XBRL tags, the real 10-K HTML structure, the Retry-After/rate behavior), the live Claude API, the real embedding model, PostgreSQL (this runs on SQLite; the SQL is plain and portable but untested elsewhere).
- Test companies are fictional and their numbers are invented.
- The retrieval relevance labels in `fin_questions.jsonl` are item-level (coarse). They tell you whether the right *section* was found, not whether the exact sentence was.

## Not financial advice

The assistant reports and explains disclosed figures. It is instructed to decline investment advice (`q12` tests that behavior).
