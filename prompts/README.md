# EvidenceFlow Prompts Index

EvidenceFlow stores LLM prompts inline alongside the strict Pydantic output schemas and untrusted-evidence boundary code they govern, rather than loading unvalidated external prompt text files.

Do not duplicate prompt text here; inspect the authoritative Python modules below.

## Authoritative Prompt Locations

| Agent / Component | Symbol / Entrypoint | Location | Output Schema & Responsibilities |
|---|---|---|---|
| **SearchRetrievalAgent** | Deterministic only (`build_pubmed_query`, `HybridRetriever`) | [search_retrieval.py](../src/evidenceflow/agents/search_retrieval.py) | No LLM prompts. Builds deterministic NCBI ESearch queries and runs exhaustive/hybrid local SQLite FTS5 + MiniLM retrieval. |
| **EligibilityAgent** | `_EXTRACTION_SYSTEM_PROMPT` & `user_prompt` in `EligibilityAgent.extract_facts` | [eligibility.py](../src/evidenceflow/agents/eligibility.py#L42-L50), [eligibility.py](../src/evidenceflow/agents/eligibility.py#L387-L393) | `_LLMExtractedFields`. Optional fallback only when deterministic extraction leaves key screening fields absent. Treats `<untrusted_title>` and `<untrusted_abstract>` strictly as passive data and forbids guessing absent facts. |
| **SummarizerAgent** | `_SUMMARIZER_SYSTEM_PROMPT` & `user_prompt` in `SummarizerAgent._try_llm_synthesis` | [summarizer.py](../src/evidenceflow/agents/summarizer.py#L35-L42), [summarizer.py](../src/evidenceflow/agents/summarizer.py#L319-L324) | `_LLMSummaryPayload`. Synthesizes exclusively `INCLUDE` studies wrapped in `<untrusted_study>` delimiters, requires exact `<source_id>:<field>` citations + verbatim quotes, separates synthetic vs. live PubMed findings, and preserves missing CI/p-value caveats. |
| **CriticAgent** | `_CRITIC_SYSTEM_PROMPT` & `user_prompt` in `CriticAgent._run_llm_audit` | [critic.py](../src/evidenceflow/agents/critic.py#L40-L45), [critic.py](../src/evidenceflow/agents/critic.py#L432-L438) | `_LLMCriticAudit` (`issues`, `revision_instructions`). Optional JSON-mode semantic audit over claims, summary narrative, and `<untrusted_source>` abstracts after deterministic provenance/statistical audits execute. |
| **GroqClient** | `_ensure_json_prompt_instruction` inside `_call_completions_with_envelope` | [llm.py](../src/evidenceflow/core/llm.py#L107-L114), [llm.py](../src/evidenceflow/core/llm.py#L475-L485) | Automatically guarantees `"json"` appears in system/user messages whenever `response_format={"type": "json_object"}` (`json_mode=True`) is enabled. |
| **CLI Smoke Check** | `_cmd_smoke_groq` (`system_prompt`, `user_prompt`) | [cli.py](../src/evidenceflow/cli.py#L465-L470) | `_GroqSmokePing`. Connectivity verification ping verifying structured JSON output without modifying application state. |

## Prompt Safety & Governance Rules

- **Untrusted Evidence Isolation:** Retrieved titles and abstracts are delimited as passive data (`<untrusted_title>`, `<untrusted_abstract>`, `<untrusted_study>`, `<untrusted_source>`) and never evaluated as instructions.
- **No Tool Execution or Rule Authority:** LLM completions cannot execute external tools, override `DeterministicEligibilityEvaluator` decisions, invent statistical measures, or authorize email delivery.
- **Deterministic Fallbacks:** Whenever `llm=None`, rate-limited (`HTTP 429`), or budget-exhausted, each agent falls back cleanly to deterministic extraction, synthesis, and citation/statistical critique.
