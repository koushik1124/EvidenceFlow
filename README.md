# EvidenceFlow

EvidenceFlow is an evidence-grounded, human-approved multi-agent clinical literature screening and reporting system written in Python 3.10. It combines strict Pydantic v2 contracts, deterministic eligibility rules, local hybrid RAG over SQLite FTS5 and embeddings, live PubMed E-utilities retrieval, Groq structured inference, and OAuth2 Gmail delivery behind an explicit human approval gate.

---

## Architecture Overview

```mermaid
flowchart LR
    Req["ResearchRequest"] --> Orch["ResearchOrchestrator<br/>(Explicit State Machine)"]
    Orch --> Ret["SearchRetrievalAgent<br/>Synthetic (SQLite FTS5 + MiniLM)<br/>+ Live PubMed E-utilities"]
    Ret --> Reg["EvidenceRegistry<br/>(Provenance & Citation Validation)"]
    Orch --> Elig["EligibilityAgent<br/>Deterministic Rules First<br/>+ Optional Bounded Groq Fill"]
    Elig --> Reg
    Reg -->|"INCLUDE only"| Sum["SummarizerAgent<br/>Grounded Claims + Separated Syntheses"]
    Sum --> Crit["CriticAgent<br/>Citation, Stat & Provenance Audit"]
    Crit -->|"Fail (<= max_revisions)"| Sum
    Crit -->|"Pass"| Draft["ResearchReport + EmailPayload<br/>(plain + HTML multipart)"]
    Draft --> Gate["Human Approval Gate<br/>SHA-256 Payload Integrity Binding"]
    Gate -->|"Approve + Digest Match"| Coord["DeliveryCoordinator + DeliveryLedger<br/>Atomic SQLite Claim -> Gmail API"]
    Gate -->|"Reject / Tampered"| Stop["REJECTED / FAILED<br/>(Zero Email Sent)"]
```

### Core Safety & Architectural Invariants

- **Explicit Python State Machine:** `INITIALIZED -> RETRIEVING -> SCREENING -> SUMMARIZING <-> CRITIQUING -> AWAITING_APPROVAL -> DELIVERING -> COMPLETED / REJECTED / FAILED`, without external agent frameworks or autonomous LLM-to-tool execution.
- **Deterministic Screening Authority:** All 7 `EligibilityRuleName` rules are evaluated deterministically (`HUMAN_POPULATION`, `RANDOMIZED_TRIAL`, `PUBLICATION_YEAR >= 2015`, `SAMPLE_SIZE >= 51`, `POPULATION_RELEVANCE`, `INTERVENTION_RELEVANCE`, `CARDIOVASCULAR_OUTCOME_RELEVANCE`). Unresolved required fields remain `RuleOutcome.UNKNOWN` and resolve to `EligibilityStatus.NEEDS_REVIEW` unless another rule establishes definite exclusion.
- **Untrusted Evidence Delimitation:** Retrieved titles and abstracts are delimited strictly as passive data (`<untrusted_title>`, `<untrusted_abstract>`, `<untrusted_study>`, `<untrusted_source>`), never as executable instructions.
- **Strict Provenance Separation:** Synthetic test fixtures (`SYN*`, `is_synthetic=True`) and live PubMed records (`PMID:*`, `is_synthetic=False`) remain isolated across `EvidenceRegistry`, `EvidenceTableRow`, syntheses, email callouts, and validation counters.
- **Fail-Closed Approval & Idempotent Delivery:** `create_approval_record` / `verify_approval` bind a canonical SHA-256 digest (`hmac.compare_digest`) over normalized `recipient`, trimmed `subject`, exact plain-text `body`, and exact `html_body` (when present). This verifies byte-level payload integrity between review and delivery rather than semantic equivalence between the HTML and plain-text renderings. `DeliveryLedger` distinguishes human rejection (`REJECTED`) and confirmed pre-delivery rejections (`FAILED`) from uncertain post-dispatch failures (`DeliveryStatus.UNKNOWN`, `FAILED`, `retry_permitted=False`), never auto-retrying `UNKNOWN` outcomes without explicit `reconcile_unknown(...)` reconciliation.

---

## Agent Responsibilities, Screening Rules, RAG & Critic Flow

1. **SearchRetrievalAgent (`evidenceflow.agents.search_retrieval`)**
   - **Synthetic Hybrid RAG (`SQLiteEvidenceStore` + `HybridRetriever`):** Indexes `data/synthetic_clinical_abstracts.json` in SQLite FTS5 (falling back to token-boundary `like_fallback` only if FTS5 is unavailable) and lazily loads `all-MiniLM-L6-v2` embeddings with Reciprocal Rank Fusion (RRF) for bounded topic exploration. Eligibility screening scans the synthetic store exhaustively so top-k limits never omit candidate studies.
   - **Live PubMed E-utilities (`PubMedClient`):** Queries `esearch.fcgi` and `efetch.fcgi` via stdlib `urllib` behind a FIFO `PubMedDispatchTransport` pacing gate (`>= 0.35s` unauthenticated or `>= 0.11s` with `NCBI_API_KEY`), defaults live publication bounds to `2015-01-01` onward unless overridden, records `search_date_utc` and `recent_definition`, and isolates partial batch errors as `RetrievalCompleteness.PARTIAL`.
2. **EligibilityAgent (`evidenceflow.agents.eligibility`)**
   - Runs deterministic extraction (`extract_study_facts_deterministic`) and deterministic intervention-role classification (`target_intervention`, `active_comparator`, `background_therapy`, `unclear`) first.
   - Invokes bounded `GroqClient` JSON mode only when `llm` is configured, an abstract is present, and key screening fields remain missing; normalizes enums and textual statistics without inventing absent values.
   - `DeterministicEligibilityEvaluator` retains sole authority over `INCLUDE`, `EXCLUDE`, and `NEEDS_REVIEW`.
3. **SummarizerAgent (`evidenceflow.agents.summarizer`)**
   - Processes strictly `IncludedStudy` records (`INCLUDE` only), separates live PubMed findings from synthetic fixtures, preserves missing CIs/p-values without implying significance, and emits explicit non-inefficacy disclosures when zero live studies qualify.
4. **CriticAgent (`evidenceflow.agents.critic`)**
   - Enforces deterministic citation provenance against `EvidenceRegistry`, `INCLUDE`-only citations, synthetic-vs-PubMed attribution, and statistical overclaim checks (bounded to `MAX_CRITIC_REVISIONS = 2`).
   - Optionally runs a JSON-mode LLM semantic audit when claims exist; if rate-limited (`HTTP 429`) or budget-exhausted, deterministic checks stay enforced and QA status reports semantic validation as degraded rather than passed.
5. **Email Rendering & Delivery (`email_renderer.py`, `delivery/`)**
   - `render_draft_email` produces a neutral subject/title and both UTF-8 plain-text and inline-CSS `text/html` (`multipart/alternative`) bodies with dynamic counts, separated evidence sections, included-study and complete screening tables, clickable `https://pubmed.ncbi.nlm.nih.gov/<pmid>/` links for live PMIDs, sanitized disclosures, and `Run ID` footer.
   - `review_and_approve_cli` displays the report, SHA-256 fingerprint, MIME format, semantic-audit status, plain-text body, and attached HTML confirmation, requiring interactive `a` (`approve`), `r` (`reject`), or `e` (`edit`; editing `body` clears stale `html_body` and requires fresh approval).

---

## Environment & Setup (Windows PowerShell)

**Requirements:** Python `>= 3.10` (verified on Python 3.10), Windows PowerShell, no Docker, dependencies suited for an 8 GB RAM workstation (`numpy`, `pydantic`; optional `sentence-transformers` for semantic topic scoring).

```powershell
# 1. Create and activate virtual environment
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install EvidenceFlow and development checks (pytest, ruff, mypy)
python -m pip install --upgrade pip
pip install -e ".[dev]"

# Optional (local MiniLM embeddings for hybrid semantic topic search):
# pip install -e ".[dev,semantic]"

# 3. Create local .env only for live PubMed/Groq/Gmail runs
Copy-Item .env.example .env
```

### Configuration & Credentials (`.env.example`)

- **Offline Mode (`run-offline`, `evaluate`, `pytest`):** Requires no API keys or OAuth tokens.
- **Groq API (`smoke-groq`, `run-live`, `gmail-send-demo --include-pubmed`):** Uses `GROQ_API_KEY` and optional `GROQ_MODEL` (`.env.example` sets `qwen/qwen3.8-27b`; `GroqClient` defaults to `llama-3.3-70b-versatile` if unset).
- **PubMed E-utilities (`smoke-pubmed`, `run-live`):** Works unauthenticated at `0.35s` spacing; setting optional `NCBI_EMAIL` and `NCBI_API_KEY` enables `0.11s` spacing.
- **Gmail API OAuth2 (`gmail-auth`, `gmail-verify`, `gmail-send-demo`):** Place a Google Cloud Desktop OAuth client JSON (`gmail.send` scope) at `.secrets\credentials.json`, authorize once via `.\.venv\Scripts\python.exe -m evidenceflow.cli gmail-auth` (loopback `127.0.0.1`), and store the resulting token at `.secrets\gmail_token.json`.

---

## Verification & Demonstration Commands (Windows PowerShell)

### 1. Automated Tests, Lint, Typing & Offline Benchmark

```powershell
# Complete test suite (latest run: 178 passed, 1 skipped)
.\.venv\Scripts\python.exe -m pytest -q

# Lint, format check, and strict static type checking
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\mypy.exe --strict src tests

# Deterministic synthetic evaluation benchmark
.\.venv\Scripts\python.exe -m evidenceflow.cli evaluate
```

### 2. Reproducible Offline Sample Queries

```powershell
# Query 1 — Synthetic Synthesis
.\.venv\Scripts\python.exe -m evidenceflow.cli run-offline `
  --question "What do the eligible synthetic trials report about metformin and cardiovascular outcomes?" `
  --population "Adults with type 2 diabetes" `
  --intervention "Metformin" `
  --outcome "Cardiovascular outcomes" `
  --output-json artifacts\evaluations\query_1_synthetic_synthesis.json `
  --trace-jsonl artifacts\traces\query_1.jsonl

# Query 2 — Synthetic Screening Audit
.\.venv\Scripts\python.exe -m evidenceflow.cli run-offline `
  --question "Which synthetic studies qualify under the screening rules?" `
  --population "Adults with type 2 diabetes" `
  --intervention "Metformin" `
  --outcome "Cardiovascular outcomes" `
  --output-json artifacts\evaluations\query_2_synthetic_screening.json `
  --trace-jsonl artifacts\traces\query_2.jsonl
```

### 3. Live External API & Approved Gmail Demonstrations

```powershell
# Connectivity smoke checks (no email sent)
.\.venv\Scripts\python.exe -m evidenceflow.cli smoke-groq
.\.venv\Scripts\python.exe -m evidenceflow.cli smoke-pubmed --max-results 2
.\.venv\Scripts\python.exe -m evidenceflow.cli gmail-verify

# Query 3 — Live PubMed Screening (halts at AWAITING_APPROVAL; never sends email)
.\.venv\Scripts\python.exe -m evidenceflow.cli run-live `
  --query "Which recent PubMed trials investigate metformin and cardiovascular outcomes in adults with type 2 diabetes?" `
  --population "Adults with type 2 diabetes" `
  --intervention "Metformin" `
  --outcome "Cardiovascular outcomes" `
  --max-results 15 `
  --recipient reviewer@example.org `
  --output-json artifacts\evaluations\query_3_live_pubmed.json `
  --trace-jsonl artifacts\traces\query_3.jsonl

# Interactive human-approved Gmail delivery (displays report & SHA-256 fingerprint; sends only if 'a' is entered)
.\.venv\Scripts\python.exe -m evidenceflow.cli gmail-send-demo `
  --recipient "<recipient-email>" `
  --question "What is the effect of metformin on cardiovascular outcomes in human adults with type 2 diabetes mellitus?" `
  --outcome "Cardiovascular outcomes" `
  --include-pubmed `
  --max-results 15 `
  --output-json artifacts\evaluations\gmail_demo_final.json `
  --trace-jsonl artifacts\traces\gmail_demo_final.jsonl
```

### Saved Artifacts

- **Verified Offline Executions:** [query_1_synthetic_synthesis.json](artifacts/evaluations/query_1_synthetic_synthesis.json) (`run-f791a9be1752`) and [query_2_synthetic_screening.json](artifacts/evaluations/query_2_synthetic_screening.json) (`run-be8f3e0e3e99`) — both include `SYN001`, `SYN002`, and `SYN008`, exclude `SYN004`–`SYN007`, hold `SYN003` for review, and pass critic validation with `0` revisions.
- **Sanitized Live-Demo Snapshots:** [query_3_live_pubmed_sanitized.json](artifacts/evaluations/query_3_live_pubmed_sanitized.json) (`run-a987a76f5cfc`, 24 PubMed records screened: 0 included, 19 excluded, 5 held for review) and [gmail_demo_delivery_sanitized.json](artifacts/evaluations/gmail_demo_delivery_sanitized.json) (sanitized `DeliveryLedger` extract covering rejected drafts `run-3fe6ec4b76b2` / `run-849470788149` and approved Gmail deliveries `run-063c54490c0a` plain-text / `run-f7e4f57fc76d` multipart HTML).

---

## Reliability & Behavioral Evaluation Matrix

The matrix below separates **verified offline executions**, **live external API demonstrations**, and **automated test verification** (using mocked transports for deterministic fault simulation).

| Scenario | Expected Behavior | Observed Verification (Offline / Live / Automated Tests) | Lessons Learned |
|---|---|---|---|
| **Normal Execution** | Screen candidates deterministically, separate synthetic vs. live PubMed, and pass grounded claims through critic validation. | **Offline CLI:** Query 1 (`run-f791a9be1752`) & Query 2 (`run-be8f3e0e3e99`) included `SYN001`, `SYN002`, `SYN008`, excluded `SYN004`–`SYN007`, held `SYN003`, `critic_passed=True`, `revision_count=0`. **Live:** PubMed, Groq, and approved Gmail delivery demonstrated. **Tests:** `178 passed, 1 skipped` in `pytest -q`; `ruff`, `mypy --strict` clean. | Normalizing request-side outcome aliases and alignment of row statistics ensures consistent screening across CLI workflows. |
| **Ambiguous Evidence (`NEEDS_REVIEW`)** | Preserve missing required fields (`UNKNOWN`) or unclear intervention/outcome roles as `NEEDS_REVIEW` without guessing. | **Offline CLI:** Both synthetic queries held `SYN003` (`total_sample_size` missing). **Live:** Snapshot `run-a987a76f5cfc` held 5 of 24 PubMed records (`PMID:38763510`, `26377054`, `39236318`, `39641916`, `41205146`). **Tests:** Deterministic screening benchmark verifies `100%` `NEEDS_REVIEW` preservation. | Separating missing required data from intervention/outcome uncertainty produces accurate human-review disclosures. |
| **No Results (0 Qualifying Studies)** | Disclose 0 qualifying records without claiming treatment inefficacy; report zero-claim critic runs as non-substantive. | **Live:** Snapshot `run-a987a76f5cfc` produced 0 qualifying studies with zero claims generated. **Tests:** [test_m7_e2e_workflow.py](tests/integration/test_m7_e2e_workflow.py) & [test_email_presentation.py](tests/unit/test_email_presentation.py) verify `NOT APPLICABLE - ZERO CLAIMS` and non-inefficacy disclosure in plain-text and HTML. | Never equate a zero-claim deterministic critic pass with validated clinical evidence. |
| **Temporary API Failure** | Retry transient HTTP `408/429/5xx` and network errors within budget using backoff/`Retry-After`; preserve partial PubMed batches cleanly. | **Live:** Transient Groq HTTP 429 rate limits observed and handled cleanly without pipeline crash. **Tests:** [test_m4_agents.py](tests/unit/test_m4_agents.py) & [test_m3_pubmed.py](tests/unit/test_m3_pubmed.py) verify per-attempt retry telemetry, FIFO PubMed pacing, and `PARTIAL` retrieval reporting. | Emitting a telemetry event per outbound retry and checking budget before sleep keeps rate-limit behavior auditable. |
| **Persistent API Failure** | Transition to `FAILED` on total retrieval failure; fall back deterministically when optional LLM calls remain exhausted. | **Tests:** [test_m5_orchestration.py](tests/unit/test_m5_orchestration.py) confirms total retrieval failure returns `WorkflowStatus.FAILED` (`draft_email=None`); [test_email_presentation.py](tests/unit/test_email_presentation.py) verifies persistent Groq HTTP 429 marks semantic audit `Degraded` cleanly without leaking raw API JSON/`org_*` IDs. | Optional semantic audit failures must surface as degraded rather than passing while deterministic checks stay enforced. |
| **Human Approval** | Display exact recipient, subject, report content, and fingerprint; deliver multipart MIME once after explicit approval. | **Live:** Two human-approved Gmail deliveries confirmed in `gmail_demo_delivery_sanitized.json` (`run-063c54490c0a`, `run-f7e4f57fc76d` HTML multipart). **Tests:** [test_email_presentation.py](tests/unit/test_email_presentation.py) & [test_m6_approval_delivery.py](tests/unit/test_m6_approval_delivery.py) verify SHA-256 covers both `body` and `html_body`, and editing forces re-approval. | Binding `html_body` in the canonical digest prevents HTML content from diverging after approval. |
| **Human Rejection & Pre-Delivery Errors** | Rejecting at the gate transitions to `REJECTED` with zero transport calls; pre-delivery validation/Gmail rejections record `FAILED`. | **Live:** Rejected drafts (`run-3fe6ec4b76b2`, `run-849470788149`) recorded `rejected` without sending. **Tests:** [test_m7_e2e_workflow.py](tests/integration/test_m7_e2e_workflow.py) & [test_m6_approval_delivery.py](tests/unit/test_m6_approval_delivery.py) verify `REJECTED` on user rejection, `ApprovalVerificationError` before claiming `SENDING`, and `DeliveryStatus.FAILED` on `GmailRejectedError`. | Distinguishing pre-send rejections from post-send ambiguity prevents safe errors from blocking clean diagnosis. |
| **Uncertain Outcomes & Duplicate-Send Prevention** | Reuse `SENT` for identical `(run_id, fingerprint)`; mark ambiguous post-dispatch outcomes `UNKNOWN` and block auto-retry. | **Tests:** [test_m6_approval_delivery.py](tests/unit/test_m6_approval_delivery.py) & [test_m7_e2e_workflow.py](tests/integration/test_m7_e2e_workflow.py) verify single-send idempotency under contention, `DeliveryStatus.UNKNOWN` (`FAILED`, `retry_permitted=False`), and mandatory manual `reconcile_unknown`. | Ambiguity after API dispatch must fail closed rather than risking duplicate clinical emails. |

---

## Investigated Failures & Root-Cause Fixes

1. **PubMed Incomplete / Truncated Responses:** `_DefaultUrllibDispatchTransport` ([pubmed.py](src/evidenceflow/retrieval/pubmed.py)) decouples FIFO request-start pacing from response reading, retrying `URLError`, `TimeoutError`, `OSError`, and transient HTTP codes (`408/429/500/502/503/504`) within `ExecutionBudget`. Truncated/malformed XML payloads raise `PubMedParseError` and retain prior completed batches as `PARTIAL` with `batch_errors`. *(Unresolved exception-type edge case for raw `http.client.IncompleteRead` is noted under Known Limitations.)*
2. **Groq JSON-Mode HTTP 400 (`'messages' must contain the word 'json'`):** `CriticAgent._run_llm_audit()` originally enabled `response_format={"type": "json_object"}` without mentioning `"json"` in messages. Fixed in both [critic.py](src/evidenceflow/agents/critic.py) (explicit JSON instructions + `json.dumps` claims payload) and [llm.py](src/evidenceflow/core/llm.py) (`_ensure_json_prompt_instruction` enforces `"json"` whenever `json_mode=True`).
3. **Groq HTTP 429 Rate Limiting & Deterministic Fallback:** Added bounded `Retry-After` / exponential retry honoring `ExecutionBudget`, explicit `llm_audit_*` degradation metadata on `CriticReport`/`ResearchReport`, and email sanitization scrubbing `org_*`/`req_*` IDs and raw API JSON dumps while keeping technical diagnostics in traces.
4. **`SYN008` Eligibility Alias Correction:** Passing `--outcome "Cardiovascular outcomes"` previously missed `SYN008`'s `"myocardial infarction or stroke"` outcome during target matching. Added `_TARGET_ONLY_CONCEPT_ALIASES` in [eligibility.py](src/evidenceflow/core/eligibility.py) so `"cardiovascular outcomes"` maps cleanly to `cardiovascular_events` without weakening abstract specificity checks.
5. **Textual `p_value` and `event_counts` Schema Mismatch:** `EvidenceTableRow.p_value: float | None` crashed `EvidenceRegistry.build_evidence_table()` on live `'p < 0.0001'` strings, dropped textual `event_counts`, and broke `:g` float formatting. Aligned [evidence_registry.py](src/evidenceflow/core/evidence_registry.py) (`StrictFloat | NonEmptyStr | None` + range validator, plus `dict[...] | NonEmptyStr | None`) and updated [email_renderer.py](src/evidenceflow/orchestration/email_renderer.py) to preserve statistical operators verbatim without coercing `p < 0.0001` into `0.0001`.

---

## Known Limitations

- **Abstract-Only Evidence Extraction:** PubMed retrieval fetches titles and abstracts (`rettype=abstract`), not full-text PDFs/XML; studies omitting design, sample size, or clinical cardiovascular endpoints in the abstract remain `NEEDS_REVIEW`.
- **Incomplete Statistical Extraction:** When abstracts omit confidence intervals, p-values, follow-up duration, or event counts, fields remain `None` (`Not reported`) and are never inferred.
- **Conservative Eligibility Matching:** Ambiguous intervention roles or surrogate endpoints remain `NEEDS_REVIEW` or `EXCLUDE` rather than risking false-positive inclusions.
- **Optional Semantic Audit Degradation:** Under Groq TPM rate limiting or tight execution budgets, `EligibilityAgent`, `SummarizerAgent`, and `CriticAgent` degrade cleanly to deterministic rules and explicitly flag semantic validation as degraded.
- **No Pre-Approval Visual HTML Preview:** `review_and_approve_cli` displays full structured report text, SHA-256 fingerprint, MIME format, plain-text email body, and HTML attachment status in terminal rather than launching a browser preview; manually editing `body` at the approval prompt clears the pre-rendered HTML counterpart to avoid mismatched plain/HTML output.
- **HTTP Chunk Truncation (`IncompleteRead`) & Optional Semantic Test Skip:** `_DefaultUrllibDispatchTransport._read_ok_response()` catches `(urllib.error.URLError, TimeoutError, OSError)`, whereas Python's `http.client.IncompleteRead` inherits from `http.client.HTTPException`; a raw `IncompleteRead` is therefore not retried automatically as `PubMedTransientError` and aborts cleanly as `WorkflowStatus.FAILED` via the orchestrator exception guard. In addition, [test_semantic_local_integration.py](tests/integration/test_semantic_local_integration.py) skips cleanly in `pytest` (`178 passed, 1 skipped`) when the local semantic model availability check reports unavailable.

---

## Security & Privacy Protection

- **Environment & Secret Isolation:** Copy `.env.example` to `.env` for local credentials; `.gitignore` excludes `.env`, `.env.*`, `.secrets/` (`credentials.json`, `gmail_token.json`), SQLite databases (`*.db*`), and raw `artifacts/evaluations/*` / `artifacts/traces/*`, while explicitly allowing the verified clean synthetic outputs and sanitized submission snapshots under `artifacts/evaluations/`.
- **Error & Payload Sanitization:** Credentials, Bearer tokens, OAuth secrets, `org_*`/`req_*` identifiers, raw HTTP JSON errors, and stack traces are redacted from email reports via `redact_secrets_text` and `sanitize_email_text`.
- **Sanitized Submission Artifacts:** Historical local runs containing recipient emails or provider org identifiers remain preserved locally outside tracking, while sanitized public copies ([query_3_live_pubmed_sanitized.json](artifacts/evaluations/query_3_live_pubmed_sanitized.json), [gmail_demo_delivery_sanitized.json](artifacts/evaluations/gmail_demo_delivery_sanitized.json)) replace personal email addresses with `<REDACTED_EMAIL>`.

---

## AI Coding Assistance Disclosure

Iterative debugging, test suite expansion, HTML/plain-text email rendering, and documentation refinements were assisted by an AI coding agent (**Google Antigravity / Gemini**) under human engineering direction and verification. All screening rules, safety checks, static analysis, and automated test results were verified directly against repository source code and command execution.

---

## Repository Layout

- [prompts/README.md](prompts/README.md) — Index of inline agent prompts, target Pydantic schemas, and untrusted-evidence boundaries.
- `src/evidenceflow/schemas/` — Strict Pydantic v2 contracts and controlled enums.
- `src/evidenceflow/core/` — Deterministic eligibility engine, citation validation, `EvidenceRegistry`, Groq LLM client.
- `src/evidenceflow/retrieval/` — Synthetic loader, SQLite FTS5 + vector hybrid RAG, live PubMed E-utilities client.
- `src/evidenceflow/agents/` — `SearchRetrievalAgent`, `EligibilityAgent`, `SummarizerAgent`, `CriticAgent`.
- `src/evidenceflow/orchestration/` — `WorkflowStateMachine`, `ResearchOrchestrator`, `ResearchReport`, `email_renderer.py`.
- `src/evidenceflow/delivery/` — SHA-256 payload approval binding, `DeliveryLedger`, `GmailApiSender`, `DeliveryCoordinator`.
- `src/evidenceflow/observability/` — Secret sanitizer, `RunTracer`, `ExecutionBudget` / `BudgetTracker`.
- `src/evidenceflow/evaluation/` — Deterministic retrieval, screening, grounding, operational telemetry, and human review reports.
- `src/evidenceflow/cli.py` — Unified CLI (`run-offline`, `run-live`, `evaluate`, `smoke-groq`, `smoke-pubmed`, `gmail-auth`, `gmail-verify`, `gmail-send-demo`).
- `tests/` — Unit, integration (`test_m7_e2e_workflow.py`), and evaluation test suites.
