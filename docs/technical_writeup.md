# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture: Graph Structure, State & Conditional Routing

The agent is implemented as an explicit LangGraph `StateGraph` (`src/graph/workflow.py`) rather than an unstructured prompt loop. Separating the workflow into focused nodes (`intake_request` → `check_request_clarity` → `clarify_request` / `plan_search` → `fetch_job_postings` → `deduplicate_postings` → `check_posting_count` → `broaden_search` / `analyse_market` → `analyse_batch` → `generate_market_brief`) makes every decision inspectable, testable, and recoverable.

All nodes communicate through a single `TypedDict` state (`MarketScoutState` in `src/state.py`). Raw operational data (`raw_job_postings`, `unique_job_postings`, `search_attempt`, `maximum_retries`) is separated from deterministic metrics (`demand_data`, `salary_data`, `skills_data`) and reducer-backed lists (`batch_analyses`, `error_messages`, `run_notes` using `operator.add`). Keeping numbers deterministic in Python utilities while reserving the LLM for clarity judgement, tool argument selection, batch theme extraction, and narrative synthesis prevents arithmetic hallucinations.

Two explicit conditional edges govern control flow:
1. **Clarity routing (`route_on_clarity`):** Routes clear requests straight to `plan_search` and ambiguous requests to `clarify_request`.
2. **Sample-size & retry routing (`route_on_posting_count`):** Routes to `broaden_search` when unique postings fall below `MIN_POSTINGS_THRESHOLD` and `retries_used < 2`, and forces progression to `analyse_market` after 2 retries so the loop can never run indefinitely.

For large result sets (`>200` postings), `route_to_batch_analysis` uses LangGraph's `Send` API to fan out slices of 50 postings across parallel `analyse_batch` nodes before merging into `generate_market_brief`. When `<3` postings are available, a guardrail forces the Hiring Outlook to `Insufficient evidence` rather than falsely labelling an empty result as `Hard to fill`.

---

## 2. Human-in-the-Loop (HITL) Pause & Resume

When `check_request_clarity` identifies an underspecified role or location (for example, `"Engineer, Texas"`), it generates 1–3 targeted questions and routes to `clarify_request`. Inside `clarify_request`, the graph calls LangGraph's `interrupt(...)` primitive with the questions payload.

`MemorySaver` persists the entire `MarketScoutState` snapshot under a session-scoped `thread_id`. Execution stops cleanly—consuming no model tokens while waiting. Once the user submits answers in the Streamlit UI or CLI, the caller invokes `graph.invoke(Command(resume=answers), config={"configurable": {"thread_id": thread_id}})`. LangGraph reloads the exact checkpoint, feeds `answers` back as the return value of `interrupt()`, merges the clarified role and location into state, and proceeds directly to `plan_search` without re-running `intake_request`. An optional second pause (`approve_search_plan`) is also supported when `require_plan_approval=True`.

---

## 3. Failure Modes & Mitigations

- **API rate limits, timeouts & malformed responses:** Handled inside `src/tools/jobs_api.py` with bounded `httpx` timeouts, HTTP `429` retry-after backoff, `401/403` credential reporting, and safe JSON validation. Errors populate `error_messages` and `run_notes` rather than crashing or faking data.
- **Misleading or incompatible compensation data:** Adzuna's `salary_is_predicted == "1"` estimates are excluded from disclosed pay stats, hourly/monthly/annual values are never mixed, unknown salary periods are never guessed, and `SalarySummary.sufficient_data` blocks salary-band recommendations when fewer than 3 comparable postings exist.
- **LLM malformed structured output or provider failures:** `with_structured_output` calls retry once and support an optional fallback model (`LLM_FALLBACK_MODEL`), falling back to a deterministic grounded brief builder if the LLM remains unavailable.
- **Remaining honest limitations:** `MemorySaver` and `InMemoryStore` do not survive process restarts; Adzuna's public API returns truncated job description snippets rather than full job pages (undercounting skills buried late in long descriptions); and multi-currency comparisons do not perform live FX conversion unless a single dominant currency is analysed.

---

## 4. What's Next

With additional time, I would:
1. Replace `MemorySaver` and `InMemoryStore` with `PostgresSaver` / `PostgresStore` so paused HITL sessions and user preferences survive server restarts and horizontal scaling.
2. Add a second verified job feed (e.g., Greenhouse/Lever public board APIs or Reed/USAJOBS) for multi-source cross-verification when Adzuna snippet coverage is thin.
3. Integrate a live daily FX rate lookup (e.g., ECB/Frankfurter API with explicit rate & timestamp logging) to normalize multi-currency searches cleanly.
4. Add user-facing streaming progress events (`graph.stream(..., stream_mode="updates")`) in Streamlit so users see each node transition live.
