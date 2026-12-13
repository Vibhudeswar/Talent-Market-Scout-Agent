# Talent Market Scout Agent — Demo Walkthrough Script (2–3 Minutes)

**Target Duration:** ~2 minutes 45 seconds  
**Setup before recording:** Open VS Code (showing `src/graph/workflow.py`, `src/state.py`, `src/tools/jobs_api.py`) and a browser tab running `streamlit run app.py`.

---

### [0:00 – 0:25] 1. Introduction & Problem Statement
> "Hi, I'm presenting my **Talent Market Scout Agent**, built for the Joveo AI Enablement assessment using LangGraph, LangChain, Pydantic, and the Adzuna Jobs API.  
> Whenever a recruiter or CSM kicks off a hiring campaign, they need quick answers: how many jobs are open, who is hiring, what salaries are being offered, and which skills to lead with. Doing this manually takes hours and lacks traceable evidence. This agent automates that research end-to-end and outputs a verified JSON and Markdown market brief."

---

### [0:25 – 0:55] 2. LangGraph Architecture & Typed State
*(Switch to `src/graph/workflow.py` and `src/state.py`)*
> "Let's look at the architecture. Instead of a single prompt loop, I built an explicit LangGraph `StateGraph` with clearly separated nodes and two conditional routing decisions:
> 1. First, `check_request_clarity` decides whether to skip straight to `plan_search` or pause at `clarify_request` using `interrupt()`.
> 2. After `fetch_job_postings`—where the Adzuna API is exposed as a LangChain `@tool` bound to the LLM and executed through `ToolNode`—we deduplicate postings and check the count. If there are too few postings, `broaden_search` retries up to a hard cap of two retries.
> 3. For larger datasets over 200 postings, `prepare_analysis` fans out batches of 50 via LangGraph's `Send` API before `generate_market_brief` builds a strict Pydantic `MarketBrief`.  
> Every piece of data flows through `MarketScoutState`, a `TypedDict` tracking the request, HITL Q&A, search attempts, deduplication counts, deterministic salary/skill metrics, and an audit log."

---

### [0:55 – 1:30] 3. Live Run 1 — Clear Request (`"Data Analyst, Bangalore"`)
*(Switch to the Streamlit UI)*
> "First, let's test a clear request: **`Data Analyst, Bangalore`**, and click **Scout Market**.  
> Because both the role and city are specific, `check_request_clarity` skips the clarification pause, drafts a search plan, invokes the `search_jobs` tool against the real Adzuna API, deduplicates the results, and produces the market brief.  
> Here we can see the market summary, the Hiring Outlook rating with a one-line evidence reason, the distinction between API total matches vs. unique postings analysed, top hiring employers with source links, compensation percentiles, and skills counted once per posting with variants like Postgres merged into PostgreSQL. We can also download the validated `market_brief.json` and `market_brief.md`."

---

### [1:30 – 2:15] 4. Live Run 2 — Ambiguous Request (`"Engineer, Texas"`)
*(Reset session in Streamlit and enter `"Engineer, Texas"`)*
> "Now let's test an ambiguous request: **`Engineer, Texas`**.  
> As expected, `check_request_clarity` flags that 'Engineer' lacks a discipline and 'Texas' is an entire state. The graph triggers LangGraph's `interrupt()` and pauses, preserving state in `MemorySaver` under this session's `thread_id`.  
> I'll answer the clarification questions—say, **Software Engineer** and **Austin, Texas**—and click **Resume Search**. Behind the scenes, the UI calls `graph.invoke(Command(resume=answers), config=config)` on the exact same `thread_id`. It resumes right from `clarify_request`, updates the search plan, fetches real postings for Austin, and generates the final brief with the Q&A recorded in the Run Notes."

---

### [2:15 – 2:45] 5. Key Engineering Decision & Honest Limitation
> "One engineering decision I'm proud of is separating deterministic math from LLM synthesis: salary percentiles, period checks, and once-per-posting skill counts are computed deterministically in Python—excluding Adzuna's ML-predicted salaries so estimates are never presented as facts—while the LLM handles ambiguity detection, tool calling, batch themes, and narrative synthesis under Pydantic guardrails.  
> One honest limitation is that `MemorySaver` is in-memory, so a server restart clears paused threads, and Adzuna's API sometimes returns snippet descriptions rather than full job pages. In production, I'd swap in `PostgresSaver` and add a second job feed. Thanks for watching!"
