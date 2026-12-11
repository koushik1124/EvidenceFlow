# EvidenceFlow

An evidence-grounded, human-approved multi-agent clinical literature screening and reporting prototype built with Python 3.10, strict Pydantic v2 contracts, SQLite persistence + FTS5/vector hybrid retrieval, live PubMed E-utilities, Groq structured inference, and OAuth2 Gmail delivery.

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
    Crit -->|"Pass"| Draft["ResearchReport + EmailPayload<br/>(plain + HTML multipart, AWAITING_APPROVAL)"]
    Draft --> Gate["Human Approval Gate<br/>SHA-256 Canonical Payload Binding"]
    Gate -->|"Approve + Exact Digest Match"| Coord["DeliveryCoordinator + DeliveryLedger<br/>Atomic SQLite Claim -> Gmail API"]
    Gate -->|"Reject / Tampered"| Stop["REJECTED / FAILED<br/>(Zero Email Sent)"]
```

### Core Safety & Architectural Invariants

- **Explicit Python State Machine:** `INITIALIZED -> RETRIEVING -> SCREENING -> SUMMARIZING <-> CRITIQUING -> AWAITING_APPROVAL -> DELIVERING -> COMPLETED / REJECTED / FAILED` — no LangGraph, CrewAI, or autonomous LLM-to-tool execution.
- **Deterministic Screening Authority:** All 7 `EligibilityRuleName` checks are evaluated deterministically (`HUMAN_POPULATION`, `RANDOMIZED_TRIAL`, `PUBLICATION_YEAR >= 2015`, `SAMPLE_SIZE >= 51`, `POPULATION_RELEVANCE`, `INTERVENTION_RELEVANCE`, `CARDIOVASCULAR_OUTCOME_RELEVANCE`). Missing required fields remain `RuleOutcome.UNKNOWN` and resolve to `EligibilityStatus.NEEDS_REVIEW` unless a hard exclusion rule fails.
- **Untrusted Evidence Delimitation:** Retrieved abstracts are treated strictly as passive data inside XML tags (`<untrusted_abstract>`, `<untrusted_study>`), never as executable instructions.
- **Strict Provenance Separation:** Synthetic fixtures (`SYN*`, `is_synthetic=True`) and live PubMed articles (`PMID:*`, `is_synthetic=False`) remain isolated in `EvidenceRegistry`, `EvidenceTableRow`, syntheses, email callouts, and Quality Assurance counters.
- **Fail-Closed Human Approval & Idempotent Delivery:** `create_approval_record` / `verify_approval` bind a canonical SHA-256 digest (`hmac.compare_digest`) across normalized `recipient`, trimmed `subject`, exact plain-text `body`, and `html_body` (when present). `DeliveryLedger` acquires an atomic SQLite `SENDING` lock keyed by `(run_id, content_fingerprint)` and **never auto-retries** `DeliveryStatus.UNKNOWN` outcomes without explicit `reconcile_unknown(...)` intervention.

---

## Agent Responsibilities, Screening Rules, RAG & Critic Flow

1. **SearchRetrievalAgent (`evidenceflow.agents.search_retrieval`)**
   - **Synthetic Hybrid RAG (`SQLiteEvidenceStore` + `HybridRetriever`):** Loads `data/synthetic_clinical_abstracts.json`, indexes records in SQLite FTS5 (`like_fallback` only if FTS5 unavailable, using token boundaries), and lazily loads `sentence-transformers` (`all-MiniLM-L6-v2`) with Reciprocal Rank Fusion (RRF) for bounded topic exploration. Candidate screening scans the synthetic store exhaustively so topic top-k limits never omit studies from eligibility evaluation.
   - **Live PubMed E-utilities (`PubMedClient`):** Queries `esearch.fcgi` and `efetch.fcgi` over stdlib `urllib` using a FIFO `PubMedDispatchTransport` pacing gate (`>= 0.35s` unauthenticated or `>= 0.11s` with `NCBI_API_KEY`), defaults live date filtering to `2015-01-01` onward unless explicitly overridden, discloses exact `search_date_utc` + `recent_definition`, and isolates partial-batch errors into `RetrievalCompleteness.PARTIAL`.

2. **EligibilityAgent (`evidenceflow.agents.eligibility`)**
   - Runs deterministic extraction first (`extract_study_facts_deterministic`) and deterministic intervention-role classification (`target_intervention`, `active_comparator`, `background_therapy`, `unclear`).
   - Only calls bounded `GroqClient` JSON mode if `llm` is configured, an abstract exists, and key screening fields remain missing; strictly normalizes LLM enums and statistical strings without guessing absent values.
   - Deterministic evaluator (`DeterministicEligibilityEvaluator`) retains final authority over `INCLUDE` / `EXCLUDE` / `NEEDS_REVIEW`.

3. **SummarizerAgent (`evidenceflow.agents.summarizer`)**
   - Receives exclusively `IncludedStudy` records (`INCLUDE` status only).
   - Separates live PubMed claims from fictional synthetic test-fixture claims, discloses missing CIs/p-values without inferring statistical significance, and generates non-inefficacy disclosures on zero-qualifying-study runs.

4. **CriticAgent (`evidenceflow.agents.critic`)**
   - Runs deterministic checks on every claim: citation provenance against `EvidenceRegistry`, `INCLUDE`-only citation enforcement, synthetic-as-PubMed misrepresentation detection, and statistical overclaim detection (e.g., `p < 0.01` when `p_value` is absent).
   - Runs an optional JSON-mode LLM semantic audit when `llm` is configured and claims are non-empty, driving up to `MAX_CRITIC_REVISIONS = 2` revision cycles. If rate-limited (`HTTP 429`) or budget-exhausted, deterministic checks stay enforced and QA status explicitly marks the semantic audit as degraded rather than passed.

5. **Email Rendering & Approval Gate (`email_renderer.py`, `delivery/`)**
   - `render_draft_email` produces a neutral report subject/title (removing `"Awaiting Human Approval"` from delivered email content) and both a clean UTF-8 plain-text fallback and inline-CSS `text/html` body (`multipart/alternative`) with dynamic KPI counts, separated evidence sections, included-study findings table, complete screening table, clickable `https://pubmed.ncbi.nlm.nih.gov/<pmid>/` links for live PMIDs, sanitized disclosures, and `Run ID` footer.
   - `review_and_approve_cli` displays the full report, SHA-256 fingerprint, MIME format, semantic audit status, plain-text body, and HTML attachment status before accepting `a` (`approve`), `r` (`reject`), or `e` (`edit`; editing `body` clears stale `html_body` and requires fresh approval).

---

## Environment & Setup (Windows PowerShell)

**Requirements:** Python `>= 3.10` (tested on Python 3.10), Windows PowerShell, no Docker, dependencies sized for an 8 GB RAM workstation (`numpy`, `pydantic`; optional `sentence-transformers` for semantic topic scoring).

```powershell
# 1. Create and activate virtual environment
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install EvidenceFlow and dev checks (pytest, ruff, mypy)
python -m pip install --upgrade pip
pip install -e ".[dev]"

# Optional (local MiniLM embeddings for hybrid semantic topic search):
# pip install -e ".[dev,semantic]"

# 3. Create local .env only for live API / Gmail runs (never commit .env or .secrets/)
Copy-Item .env.example .env
```

### Credential & Model Configuration (`.env.example`)

- **Offline Mode (`run-offline`, `evaluate`, `pytest`):** Requires zero API keys or OAuth tokens.
- **Groq API (`smoke-groq`, `run-live`, `gmail-send-demo --include-pubmed`):**
  - `GROQ_API_KEY`: required for live Groq calls (never logged or included in emails/traces).
  - `GROQ_MODEL`: `.env.example` configures `qwen/qwen3.8-27b`; when unset in `GroqClient`, defaults to `llama-3.3-70b-versatile`.
- **PubMed E-utilities (`smoke-pubmed`, `run-live`):** Unauthenticated calls work with strict `0.35s` pacing; setting optional `NCBI_EMAIL` and `NCBI_API_KEY` enables `0.11s` pacing.
- **Gmail API OAuth2 (`gmail-auth`, `gmail-verify`, `gmail-send-demo`):**
  1. Create a Google Cloud Desktop OAuth client JSON (`gmail.send` scope) and place it at `.secrets\credentials.json` (`GMAIL_CREDENTIALS_PATH`).
  2. Run `.\.venv\Scripts\python.exe -m evidenceflow.cli gmail-auth` and complete browser consent via loopback `127.0.0.1`.
  3. Token JSON saves atomically to `.secrets\gmail_token.json` (`GMAIL_TOKEN_PATH`).

---

## Exact PowerShell Demonstration Commands

### A. Offline Quality Gates & Benchmark

```powershell
# 1. Complete automated test suite (178 passed, 1 skipped when local MiniLM integration guard triggers)
.\.venv\Scripts\python.exe -m pytest -q

# 2. Lint, format check, and strict static typing
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\mypy.exe --strict src tests

# 3. Deterministic M7.4 evaluation benchmark
.\.venv\Scripts\python.exe -m evidenceflow.cli evaluate
```

### B. Assessment Sample Queries (Verified & Interview-Ready)

```powershell
# Query 1 — Synthetic Synthesis (run-offline)
# Expected: INCLUDE SYN001, SYN002, SYN008 | NEEDS_REVIEW SYN003 | EXCLUDE SYN004..SYN007 | critic_passed=true, revisions=0
.\.venv\Scripts\python.exe -m evidenceflow.cli run-offline `
  --question "What do the eligible synthetic trials report about metformin and cardiovascular outcomes?" `
  --population "Adults with type 2 diabetes" `
  --intervention "Metformin" `
  --outcome "Cardiovascular outcomes" `
  --output-json artifacts\evaluations\query_1_synthetic_synthesis.json `
  --trace-jsonl artifacts\traces\query_1.jsonl

# Query 2 — Synthetic Screening Audit (run-offline)
# Expected: INCLUDE SYN001, SYN002, SYN008 | NEEDS_REVIEW SYN003 | EXCLUDE SYN004..SYN007 | critic_passed=true, revisions=0
.\.venv\Scripts\python.exe -m evidenceflow.cli run-offline `
  --question "Which synthetic studies qualify under the screening rules?" `
  --population "Adults with type 2 diabetes" `
  --intervention "Metformin" `
  --outcome "Cardiovascular outcomes" `
  --output-json artifacts\evaluations\query_2_synthetic_screening.json `
  --trace-jsonl artifacts\traces\query_2.jsonl

# Query 3 — Live PubMed Screening (stops at AWAITING_APPROVAL; never sends email)
.\.venv\Scripts\python.exe -m evidenceflow.cli run-live `
  --query "Which recent PubMed trials investigate metformin and cardiovascular outcomes in adults with type 2 diabetes?" `
  --population "Adults with type 2 diabetes" `
  --intervention "Metformin" `
  --outcome "Cardiovascular outcomes" `
  --max-results 25 `
  --recipient reviewer@example.org `
  --output-json artifacts\evaluations\query_3_live_pubmed_interview.json `
  --trace-jsonl artifacts\traces\query_3_interview.jsonl
```

### C. Individual Smoke Checks & Approved Gmail Delivery Demo

```powershell
# Connectivity smoke checks (no email sent)
.\.venv\Scripts\python.exe -m evidenceflow.cli smoke-groq
.\.venv\Scripts\python.exe -m evidenceflow.cli smoke-pubmed --max-results 2
.\.venv\Scripts\python.exe -m evidenceflow.cli gmail-verify

# Final interactive Gmail delivery demo (displays report & SHA-256 fingerprint; sends ONLY if user types 'a')
.\.venv\Scripts\python.exe -m evidenceflow.cli gmail-send-demo `
  --recipient "<recipient-email>" `
  --question "What is the effect of metformin on cardiovascular outcomes in human adults with type 2 diabetes mellitus?" `
  --outcome "Cardiovascular outcomes" `
  --include-pubmed `
  --max-results 25 `
  --output-json artifacts\evaluations\gmail_demo_final.json `
  --trace-jsonl artifacts\traces\gmail_demo_final.jsonl
```

---

### Verified Submission Artifacts & Historical vs. Live Evidence

- **Clean Verified Synthetic Artifacts (Trackable via `.gitignore` exceptions):**
  - [query_1_synthetic_synthesis.json](artifacts/evaluations/query_1_synthetic_synthesis.json) (`run-32328d58cf02`) & [query_2_synthetic_screening.json](artifacts/evaluations/query_2_synthetic_screening.json) (`run-425b7e21809a`) — regenerated synthetic evaluation outputs confirming `SYN001, SYN002, SYN008` included, `SYN004..SYN007` excluded, `SYN003` held for review, `critic_passed=true`, and `revision_count=0`.
- **Sanitized Historical Evidence Copies (Trackable via `.gitignore` exceptions):**
  - [query_3_live_pubmed_sanitized.json](artifacts/evaluations/query_3_live_pubmed_sanitized.json) — redacted snapshot of the historical pre-interview live PubMed run (`run-a987a76f5cfc`, `2026-12-10T17:30:54Z`: `24` retrieved, `0` included, `19` excluded, `5` needing review, using the earlier plain-text draft email schema). Kept clearly distinct from the **upcoming live Query 3 demonstration** during the technical interview.
  - [gmail_demo_delivery_sanitized.json](artifacts/evaluations/gmail_demo_delivery_sanitized.json) — sanitized audit extract of the historical Gmail demonstration from `DeliveryLedger`, confirming interactive rejections (`run-3fe6ec4b76b2`, `run-849470788149`) and two human-approved deliveries (`run-063c54490c0a` plain-text and `run-f7e4f57fc76d` final multipart HTML + plain-text delivery) with personal email addresses redacted.
- **Note on Traces Directory:** `.gitignore` ignores generated `artifacts/evaluations/*` and `artifacts/traces/*` except the explicit clean evaluation files above and optional clean trace paths `artifacts/traces/query_1.jsonl` and `artifacts/traces/query_2.jsonl`.

## Reliability & Behavioral Evaluation Matrix

The matrix below distinguishes **verified live demonstrations** from **mocked automated test verification**. No metrics or outcomes are fabricated.

| Scenario | Expected Behavior | Actual Observed Behavior (Live vs. Mocked) | Lessons Learned |
|---|---|---|---|
| **Normal Execution** | Screen candidates deterministically, separate synthetic vs. live PubMed, validate citations cleanly with critic pass. | **Live:** Regenerated Query 1 (`run-32328d58cf02`) & Query 2 (`run-425b7e21809a`) included `SYN001, SYN002, SYN008`, excluded `SYN004..SYN007`, held `SYN003`, `critic_passed=True`, `revision_count=0`. Live PubMed retrieval & Groq smoke checks executed successfully. **Mocked:** Full suite (`178 passed, 1 skipped`). | Normalized request-side aliases and schema alignment ensured identical dispositions across offline CLI, `evaluate`, and `gmail-send-demo`. |
| **Ambiguous Evidence (`NEEDS_REVIEW`)** | Preserve missing required attributes (`UNKNOWN`) or unclear intervention/outcome relevance as `NEEDS_REVIEW` without guessing. | **Live:** Query 1 & Query 2 held `SYN003` (`total_sample_size` missing). Query 3 (`run-a987a76f5cfc`, 24 PubMed records) held 5 abstracts (`PMID:38763510`, `26377054`, `39236318`, `39641916`, `41205146`) for human review with field-specific rationales. **Mocked:** M1–M7 screening benchmark tests confirm `100%` `NEEDS_REVIEW` preservation. | Distinguishing missing data (`missing_fields`) from relevance/role uncertainty eliminates misleading disclosure banners. |
| **No Results (0 Qualifying Studies)** | Disclose 0 qualifying records honestly; never claim treatment inefficacy; mark zero-claim critic runs as N/A rather than substantive pass. | **Live:** Query 3 (`run-a987a76f5cfc`) returned 0 qualifying of 24 PubMed records and stopped cleanly without fabricated claims. **Mocked:** [test_m7_e2e_workflow.py](tests/integration/test_m7_e2e_workflow.py) & [test_email_presentation.py](tests/unit/test_email_presentation.py) verify `NOT APPLICABLE - ZERO CLAIMS` and non-inefficacy wording in both plain-text and HTML. | Separating "critic executed cleanly" from "live clinical claims validated" avoids false confidence when 0 studies qualify. |
| **Temporary API Failure** | Retry transient HTTP `408/429/5xx` & timeouts cleanly within budget using `Retry-After`/backoff; disclose partial batch errors. | **Live:** Observed real Groq HTTP 429 TPM rate-limit events recorded cleanly in trace artifacts during `gmail-send-demo` runs without crashing. **Mocked:** [test_m4_agents.py](tests/unit/test_m4_agents.py) & [test_m3_pubmed.py](tests/unit/test_m3_pubmed.py) verify retry telemetry, pacing under thread contention, and `PARTIAL` PubMed disclosure. | Every retry attempt needs its own telemetry event and budget check before sleep/dispatch so rate limits remain observable. |
| **Persistent API Failure** | Abort cleanly as `FAILED` if all retrieval fails; degrade gracefully to deterministic extraction/audit if LLM stays unavailable or rate-limited. | **Mocked:** [test_m5_orchestration.py](tests/unit/test_m5_orchestration.py) confirms complete retrieval failure yields `WorkflowStatus.FAILED` & `draft_email=None`; [test_email_presentation.py](tests/unit/test_email_presentation.py) confirms HTTP 429 in `CriticAgent` marks semantic audit `Degraded`, suppresses raw JSON/`org_...` leaks, and keeps deterministic checks enforced. | Degraded optional semantic audits must never be rendered as "Passed" in human-facing reports while keeping diagnostics in traces. |
| **Human Approval** | Display exact recipient, subject, report content, and fingerprint; require explicit approval and deliver identical multipart MIME once. | **Live:** Real human-approved Gmail delivery with multipart inline-CSS HTML + plain-text formatting demonstrated cleanly. **Mocked:** [test_email_presentation.py](tests/unit/test_email_presentation.py) & [test_m6_approval_delivery.py](tests/unit/test_m6_approval_delivery.py) verify SHA-256 fingerprint covers both `body` and `html_body`, and editing invalidates prior approvals. | Including `html_body` in the canonical digest guarantees styled HTML cannot drift from approved plain-text content. |
| **Human Rejection** | Entering `r` / `reject` transitions to `REJECTED`, persists audit decision in ledger, and invokes `EmailSender` zero times. | **Mocked:** [test_m7_e2e_workflow.py](tests/integration/test_m7_e2e_workflow.py) (`test_gmail_demo_consistency_critic_scope_and_approval_safety`) & [test_m6_approval_delivery.py](tests/unit/test_m6_approval_delivery.py) verify `WorkflowStatus.REJECTED` with zero transport calls. | Failing closed before any `SENDING` ledger claim guarantees rejections never dispatch an outbound request. |
| **Duplicate-Send Prevention** | Repeat delivery for identical `(run_id, fingerprint)` reuses `SENT` without resending; `UNKNOWN` outcomes block auto-retry. | **Mocked:** [test_m6_approval_delivery.py](tests/unit/test_m6_approval_delivery.py) & [test_m7_e2e_workflow.py](tests/integration/test_m7_e2e_workflow.py) verify single-send idempotency, atomic `SENDING` locking under contention, and mandatory manual `reconcile_unknown` on `DeliveryStatus.UNKNOWN`. | Network/timeout ambiguity after SMTP/API POST must halt idempotently rather than risking duplicate clinical emails. |

---

## Investigated Failures & Root-Cause Fixes

1. **PubMed Incomplete / Partial HTTP & XML Responses:** `_DefaultUrllibDispatchTransport` (`src/evidenceflow/retrieval/pubmed.py`) decouples FIFO request-start pacing from blocking response reads; transient `URLError`/timeouts/5xx retry cleanly within `ExecutionBudget`, while XML truncation/malformed EFetch pages raise `PubMedParseError` and already-completed batches preserve records as `RetrievalCompleteness.PARTIAL` with `batch_errors`. *(Residual edge case noted in Limitations below for `http.client.IncompleteRead`.)*
2. **Groq JSON-Mode HTTP 400 (`'messages' must contain the word 'json'`):** `CriticAgent._run_llm_audit()` enabled `response_format={"type": "json_object"}` without `"json"` in its system or user messages. Fixed both in [critic.py](src/evidenceflow/agents/critic.py) (explicit JSON array instructions + `json.dumps` payload) and defensively in [llm.py](src/evidenceflow/core/llm.py) via `_ensure_json_prompt_instruction()` whenever `json_mode=True`.
3. **Groq HTTP 429 Rate Limiting & Deterministic Fallback:** Added bounded `Retry-After` + exponential retry respecting `BudgetTracker` ceilings in `GroqClient`, structured `llm_audit_*` degradation metadata on `CriticReport` / `ResearchReport`, sanitized technical diagnostics retained in `.jsonl` trace artifacts, and email-layer redaction (`sanitize_email_text`) preventing `org_...`/`req_...` or raw API JSON leaks into reports.
4. **`SYN008` Eligibility Alias Mismatch:** `Query 1` and `Query 2` initially classified `SYN008` (`outcome="myocardial infarction or stroke"`) as `NEEDS_REVIEW` under `--outcome "Cardiovascular outcomes"` because `"cardiovascular outcomes"` lacked a request-side concept mapping, unlike `"cardiovascular events"`. Added `_TARGET_ONLY_CONCEPT_ALIASES` in [eligibility.py](src/evidenceflow/core/eligibility.py) so `"cardiovascular outcomes"` resolves cleanly to `cardiovascular_events` without loosening abstract specificity rules.
5. **Textual `p_value` and `event_counts` Schema Mismatch:** `EvidenceTableRow.p_value` was initially typed as `float | None` (crashing `EvidenceRegistry.build_evidence_table()` on live extracted `'p < 0.0001'`), `event_counts` dropped `str` values, and `:g` float formatting failed on inequality strings. Aligned `EvidenceTableRow` types with `ExtractedStudyFacts` (`StrictFloat | NonEmptyStr | None` + range validator, and `dict[...] | NonEmptyStr | None`) and updated `_format_p_value` / `_format_event_counts` in [email_renderer.py](src/evidenceflow/orchestration/email_renderer.py) to preserve inequalities verbatim without coercing `p < 0.0001` into `0.0001`.

---

## Remaining Limitations (Disclosed Honestly)

- **Abstract-Only Evidence Extraction:** Live PubMed retrieval uses EFetch abstracts (`rettype=abstract`) and does not download full-text XML/PDFs; studies omitting design, sample size, or clinical CV endpoints in the abstract remain `NEEDS_REVIEW`.
- **Incomplete Statistical Extraction:** When abstracts omit confidence intervals, p-values, follow-up duration, or per-arm denominators, fields remain `None` (`Not reported`), preventing statistical significance claims.
- **Conservative Eligibility Matching:** Ambiguous drug-role phrases or surrogate-only endpoints stay `NEEDS_REVIEW` or `EXCLUDE` to avoid false-positive inclusions.
- **Optional Semantic Audit Degradation:** Under Groq TPM rate limiting or tight execution budgets, `EligibilityAgent`, `SummarizerAgent`, and `CriticAgent` degrade cleanly to deterministic checks, surfacing degraded QA status honestly.
- **No Pre-Approval Visual HTML Preview in Browser:** `review_and_approve_cli` displays all report sections, SHA-256 fingerprint, MIME format, plain-text body, and attached HTML confirmation in terminal rather than spawning a browser HTML preview window; manually editing plain-text `body` at the `[e]` prompt clears the pre-rendered HTML alternative so approved text and delivered MIME never diverge.
- **Unittest Semantic Guard & Truncated Chunk Edge Case:** One integration test ([test_semantic_local_integration.py](tests/integration/test_semantic_local_integration.py)) skips cleanly during `pytest` (`178 passed, 1 skipped`) when offline/cache availability check is inactive; `http.client.IncompleteRead` inherits from `HTTPException` rather than `OSError`, so mid-stream HTTP chunk truncation raises `PubMedParseError`/failure cleanly rather than silently accepting truncated XML.

---

## Security & Public-Submission Sanitization Audit

- **Git Ignore Protection (`.gitignore`):** Excludes `.env`, `.env.*` (preserving `.env.example`), `.venv/`, `*.db*`, `.secrets/` (`credentials.json`, `gmail_token.json`), raw `artifacts/evaluations/*`, and `artifacts/traces/*`, while explicitly whitelisting clean synthetic artifacts (`query_1_synthetic_synthesis.json`, `query_2_synthetic_screening.json`, `query_1.jsonl`, `query_2.jsonl`) and sanitized submission copies (`query_3_live_pubmed_sanitized.json`, `gmail_demo_delivery_sanitized.json`). **Note:** No `.git` repository has been initialized.
- **Local-Only Sensitive / Private Files Preserved Unmodified (Do NOT commit or publish):**
  - `.env` — live `GROQ_API_KEY`, `NCBI_API_KEY`, `NCBI_EMAIL`.
  - `.secrets/credentials.json` & `.secrets/gmail_token.json` — Google Desktop OAuth client & live tokens.
  - `data/evidenceflow_delivery.db` — SQLite delivery ledger containing test recipient email addresses and Gmail message IDs.
  - `artifacts/evaluations/query_3_live_pubmed.json` — original historical Query 3 snapshot containing the personal recipient address inside `draft_email.recipient` (use [query_3_live_pubmed_sanitized.json](artifacts/evaluations/query_3_live_pubmed_sanitized.json) for publication).
  - Any live `.jsonl` traces written to `artifacts/traces/` during `run-live` or `gmail-send-demo` — keep ignored locally since trace error telemetry preserves provider `org_*` strings for debugging.

---

## AI Coding Assistance Disclosure

Architecture refinement, bug diagnosis, test suite expansion, HTML/plain-text email rendering, and documentation updates were assisted by an AI coding agent (**Google Antigravity / Gemini**) under human engineering direction and verification. All source behavior, deterministic screening rules, security boundaries, static checks, and pytest/Ruff/Mypy gates were verified directly against repository code and terminal execution.

---

## 5–10 Minute Technical Walkthrough Guide (Interview)

1. **Minute 0:00–1:30 — Problem & Safety Architecture (`README.md`, `schemas/models.py`, `workflow.py`):** Show the Mermaid state-machine diagram; highlight zero LangGraph/autonomous tool use, strict Pydantic boundaries, and separation between LLM extraction (`EligibilityAgent`) and deterministic rule decisions (`DeterministicEligibilityEvaluator`).
2. **Minute 1:30–3:00 — Retrieval & Screening Determinism (`retrieval/`, `core/eligibility.py`, `query_1` & `query_2`):** Explain exhaustive screening + hybrid FTS5/MiniLM RAG for topic search, `2015+` & `N >= 51` rules, intervention-role disambiguation, and why `SYN008` includes while `SYN003` holds for human review (`178 passed, 1 skipped`, `evaluate` `1.0000`).
3. **Minute 3:00–4:30 — Evidence Registry, Critic & Error Hardening (`evidence_registry.py`, `critic.py`, `email_renderer.py`):** Show citation/stat validation, zero-claim disclosure, HTTP 400 JSON-mode fix, HTTP 429 degraded semantic audit handling, and the `p < 0.0001` textual statistics preservation fix.
4. **Minute 4:30–6:30 — Live Query 3 Run (`run-live`):** Execute the Query 3 PowerShell command live against NCBI PubMed + Groq, inspect real-time retrieved PMIDs, `NEEDS_REVIEW` vs. `EXCLUDE` rationales, and stop safely at `AWAITING_APPROVAL` with `email_sent: false`.
5. **Minute 6:30–8:30 — Human Approval Gate, Idempotent Ledger & HTML Email (`approval.py`, `store.py`, `gmail.py`):** Walk through SHA-256 payload digest verification (covering both plain-text + HTML), edit invalidation, `DeliveryLedger` `SENDING`/`UNKNOWN` non-retry guarantees, and show the rendered HTML email delivered in the approved Gmail demo.
6. **Minute 8:30–10:00 — Quality Gates & Q&A:** Summarize automated verification (`pytest`, `ruff`, `mypy --strict`), honest limitations (abstract-only PubMed, optional semantic fallback), and security hygiene (`.gitignore`, `.secrets/`).

---

## Repository Layout

- `prompts/README.md` — Index of inline agent prompt locations, Pydantic schemas, and untrusted-evidence safety boundaries.
- `src/evidenceflow/schemas/` — Strict Pydantic v2 contracts and controlled enums (`EmailPayload`, `CriticReport`, `ExtractedStudyFacts`, etc.).
- `src/evidenceflow/core/` — Deterministic eligibility engine, citation validation, `EvidenceRegistry` (`EvidenceTableRow`), `GroqClient`.
- `src/evidenceflow/retrieval/` — Synthetic loader, SQLite FTS5 + vector hybrid RAG, live PubMed E-utilities client (`PubMedDispatchTransport`).
- `src/evidenceflow/agents/` — `SearchRetrievalAgent`, `EligibilityAgent`, `SummarizerAgent`, `CriticAgent`.
- `src/evidenceflow/orchestration/` — `WorkflowStateMachine`, `ResearchOrchestrator`, `ResearchReport`, `email_renderer.py`.
- `src/evidenceflow/delivery/` — SHA-256 payload approval binding, `DeliveryLedger`, `GmailApiSender`, `DeliveryCoordinator`.
- `src/evidenceflow/observability/` — Secret sanitizer, `RunTracer` (in-memory & JSONL), `ExecutionBudget` / `BudgetTracker`.
- `src/evidenceflow/evaluation/` — M7.4 deterministic retrieval, screening, grounding, operational telemetry, and human rubric reports.
- `src/evidenceflow/cli.py` — Unified CLI (`run-offline`, `run-live`, `evaluate`, `smoke-groq`, `smoke-pubmed`, `gmail-auth`, `gmail-verify`, `gmail-send-demo`).
- `tests/` — Unit, integration (`test_m7_e2e_workflow.py`), and evaluation suites.
