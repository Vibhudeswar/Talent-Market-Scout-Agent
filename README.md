# Talent Market Scout Agent

An evidence-backed, human-in-the-loop AI agent built with **LangGraph** and **LangChain** that automates talent market research from live job postings and produces a structured market brief (`JSON` and `Markdown`) for recruiters and hiring managers.

---

## 1. Project Overview & Problem Statement

Before launching a hiring campaign, recruiters and Customer Success Managers (CSMs) need answers to core market questions:
- How many roles are actively open?
- Which employers are hiring?
- What compensation ranges are employers offering?
- Which technical skills are most frequently requested?
- How competitive is the market, and what should the job description lead with?

Answering these manually across job boards is slow and rarely backed by traceable evidence. **Talent Market Scout Agent** automates this workflow using an explicit LangGraph `StateGraph`: it checks whether the request is clear, pauses via `interrupt()` when clarification is needed, executes real Jobs API tool calls (`@tool`) bound to an LLM, deduplicates postings, retries with broader criteria if volume is low (up to 2 retries), analyses demand/pay/skills (splitting >200 postings into batches via LangGraph's `Send` API), and produces a Pydantic-validated brief.

---

## 2. Key Features

- **Explicit LangGraph `StateGraph`** with 11+ clearly separated nodes and conditional routing edges.
- **True Human-in-the-Loop (HITL)** using `interrupt()`, `Command(resume=...)`, `MemorySaver`, and a stable `thread_id`.
- **Optional Second HITL Pause** (`require_plan_approval=True`) allowing the user to approve or edit the drafted search plan before calling the Jobs API.
- **Real LangChain Tool Calling** (`@tool search_jobs` bound via `llm.bind_tools(...)` and executed via LangGraph `ToolNode`).
- **Adzuna Jobs API Integration** with pagination, country inference, rate-limit retry (`429`), timeout handling, malformed payload guards, and exclusion of ML-predicted salaries from observed compensation stats.
- **Deterministic Deduplication & Bounded Retries** (ID → normalized URL → `(title, company, location)` fallback; max 2 broadening retries).
- **Rigorous Compensation & Skills Hygiene** (single currency and period, no silent period assumptions, no invented FX rates, skill variant normalization counted once per posting).
- **Large-Dataset Batching (`>200` postings)** via LangGraph `Send` API fan-out (`analyse_batch`) and deterministic aggregation.
- **Pydantic Structured Output** (`MarketBrief`) exported to `market_brief.json` and `market_brief.md`.
- **Long-Term User Preferences (Bonus)** via LangGraph `InMemoryStore` (remembers preferred currency across runs).
- **Minimal Streamlit Web UI** (`app.py`) and CLI runner (`run_scout.py`) connected directly to the compiled graph.

---

## 3. Technology Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11+ (verified on Python 3.13) |
| Agent Orchestration | LangGraph (`StateGraph`, `MemorySaver`, `InMemoryStore`, `Send`, `ToolNode`, `interrupt`, `Command`) |
| LLM Integration | LangChain (`langchain`, `langchain-core`, `langchain-google-genai`, `langchain-openai`) |
| Default / Configurable LLM | Google Gemini (`gemini-3.5-flash-lite` default; OpenAI & fallback model configurable via `.env`) |
| Jobs Data Source | Adzuna Jobs API via `httpx` |
| Structured Output & Validation | Pydantic v2 (`MarketBrief` and sub-models) |
| Frontend | Streamlit (`app.py`) |
| Testing | `pytest` |

---

## 4. Architecture & LangGraph Workflow

```mermaid
flowchart TD
    S([START]) --> A[intake_request]
    A -->|fatal_error| ERR[handle_errors]
    A -->|valid| B[check_request_clarity]
    B -->|ambiguous| C["clarify_request (interrupt)"]
    C -->|Command resume| D[plan_search]
    B -->|clear| D
    D -->|require_plan_approval| E["approve_search_plan (interrupt)"]
    E -->|Command resume| F[fetch_job_postings]
    D -->|default| F
    F --> G[deduplicate_postings]
    G --> H[check_posting_count]
    H -->|too few & retries < 2| I[broaden_search]
    I --> F
    H -->|enough or retries == 2| J[analyse_market]
    J -->|Send batches| K[analyse_batch]
    J -->|0 postings| L[generate_market_brief]
    K --> L
    F -->|fatal config error| ERR
    L --> Z([END])
    ERR --> Z
```

### Node Responsibilities

1. **`intake_request`**: Parses initial role/location/filters, initializes retry counters, and reads saved currency preferences from LangGraph `Store`.
2. **`check_request_clarity`**: Uses structured LLM output (`ClarityAssessment`) to decide if the request is actionable or ambiguous (generating 1–3 targeted questions if ambiguous).
3. **`clarify_request`**: Calls `interrupt()` to pause the graph, surfaces the questions, and resumes from the exact checkpoint via `Command(resume=...)` to merge answers into `job_role` and `location`.
4. **`plan_search`**: Produces a `SearchPlan` (primary title, alternative titles, location, country code, date window, target postings).
5. **`approve_search_plan`** *(optional)*: Second `interrupt()` checkpoint when `require_plan_approval=True`.
6. **`fetch_job_postings`**: Binds `@tool search_jobs` to the LLM, executes tool calls via `ToolNode`, feeds `ToolMessage` results back to the LLM, and records retrieved postings and API metadata.
7. **`deduplicate_postings`**: Removes duplicates by `(source, posting_id)`, normalized URL (stripping tracking query parameters), and `(title, company, location)` fallback (only when company is known).
8. **`check_posting_count`**: Checks whether `unique_job_postings >= MIN_POSTINGS_THRESHOLD` or `retries_used >= 2`.
9. **`broaden_search`**: Adjusts `primary_title` to an alternative title, expands `date_range_days` (up to 90), or widens `City, State` to `State` before retrying.
10. **`analyse_market`**: Computes deterministic `DemandSummary` (including location & category distributions), `SalarySummary`, `SkillSummary` (with required vs. preferred breakdown), and employer summaries.
11. **`analyse_batch`**: Executed via LangGraph `Send` API across slices of `ANALYSIS_BATCH_SIZE` (50 postings per batch), enabling safe processing of `>200` postings without exceeding context limits.
12. **`generate_market_brief`**: Merges batch extractions, synthesizes the Pydantic `MarketBrief` with strict grounding guardrails (enforcing `"Insufficient evidence"` when `<3` postings exist), renders Markdown, and persists currency preference to `Store`.
13. **`handle_errors`**: Generates an honest failure brief without fabricating data when an unrecoverable intake or credential error occurs.

---

## 5. Typed Graph State (`MarketScoutState`)

Defined in [src/state.py](file:///c:/Users/sailo/OneDrive/Documents/Desktop/Joveo%20Project/src/state.py):

| Field | Type | Purpose | Read / Written By |
| --- | --- | --- | --- |
| `user_request` | `str` | Raw hiring request input | Written: caller, `intake_request`; Read: `check_request_clarity`, `generate_market_brief` |
| `user_id` | `str` | User key for LangGraph `Store` preferences | Written: caller, `intake_request`; Read: `intake_request`, `generate_market_brief` |
| `job_role` | `Optional[str]` | Target role/title | Written: `intake_request`, `check_request_clarity`, `clarify_request`; Read: `plan_search`, `prepare_analysis` |
| `location` | `Optional[str]` | Target city/region | Written: `intake_request`, `check_request_clarity`, `clarify_request`; Read: `plan_search`, `prepare_analysis` |
| `country_code` | `Optional[str]` | Two-letter Adzuna country code | Written: `intake_request`, `check_request_clarity`, `clarify_request`; Read: `plan_search` |
| `seniority` | `Optional[str]` | Optional seniority filter | Written: `intake_request`, `check_request_clarity`, `clarify_request`; Read: `plan_search` |
| `employment_type` | `Optional[str]` | Optional employment type (`full_time`, `contract`, etc.) | Written: `intake_request`, `check_request_clarity`, `clarify_request`; Read: `fetch_job_postings` |
| `work_mode` | `Optional[str]` | Optional work mode (`remote`, `hybrid`, `onsite`) | Written: `intake_request`, `check_request_clarity`, `clarify_request`; Read: `plan_search` |
| `currency` | `Optional[str]` | Preferred compensation currency | Written: `intake_request`, `clarify_request`; Read: `prepare_analysis`, `generate_market_brief` |
| `require_plan_approval` | `bool` | Enables optional second HITL pause | Written: caller, `intake_request`; Read: `route_after_plan` |
| `is_request_clear` | `bool` | Routing decision flag for clarity | Written: `check_request_clarity`, `clarify_request`; Read: `route_on_clarity` |
| `clarity_reasoning` | `Optional[str]` | Explanation for clarity classification | Written: `check_request_clarity`; Read: `clarify_request` |
| `clarification_questions` | `list[str]` | 1–3 targeted questions when ambiguous | Written: `check_request_clarity`; Read: `clarify_request`, `generate_market_brief` |
| `clarification_answers` | `dict[str, str]` | User answers from `Command(resume=...)` | Written: `clarify_request`; Read: `plan_search`, `generate_market_brief` |
| `search_plan` | `Optional[dict[str, Any]]` | Primary/alt titles, location, date window, target count | Written: `plan_search`, `approve_search_plan`, `broaden_search`; Read: `fetch_job_postings` |
| `plan_approved` | `bool` | Whether plan approval pause completed | Written: `plan_search`, `approve_search_plan`; Read: `route_after_plan` |
| `search_attempt` | `int` | Search cycle counter (1 initial + up to 2 retries) | Written: `intake_request`, `fetch_job_postings`; Read: `check_posting_count`, `broaden_search` |
| `maximum_retries` | `int` | Hard cap on broadening retries (2) | Written: `intake_request`; Read: `check_posting_count` |
| `broadening_history` | `list[str]` | Audit list of broadening adjustments | Written: `broaden_search`; Read: `generate_market_brief` |
| `raw_job_postings` | `list[dict[str, Any]]` | Cumulative raw postings across attempts | Written: `fetch_job_postings`; Read: `deduplicate_postings` |
| `api_total_reported` | `Optional[int]` | Total matches reported by Adzuna `count` | Written: `fetch_job_postings`; Read: `prepare_analysis` |
| `unique_job_postings` | `list[dict[str, Any]]` | Deduplicated postings | Written: `deduplicate_postings`; Read: `check_posting_count`, `prepare_analysis`, `generate_market_brief` |
| `total_postings` | `int` | Total retrieved raw count | Written: `deduplicate_postings`; Read: `prepare_analysis` |
| `duplicates_removed` | `int` | Count of removed duplicates | Written: `deduplicate_postings`; Read: `prepare_analysis` |
| `enough_postings` | `bool` | Routing flag for count / retry exhaustion | Written: `check_posting_count`; Read: `route_on_posting_count` |
| `batch_analyses` | `Annotated[list[dict[str, Any]], operator.add]` | Reducer collecting `Send` batch extractions | Written: `analyse_batch`; Read: `generate_market_brief` |
| `demand_data`, `salary_data`, `skills_data`, `employer_data` | `dict` / `list` | Deterministic market metrics | Written: `prepare_analysis`; Read: `generate_market_brief` |
| `analysis_results` | `Optional[dict[str, Any]]` | Merged qualitative batch themes | Written: `generate_market_brief`; Read: caller |
| `market_brief` | `Optional[dict[str, Any]]` | Validated `MarketBrief` JSON dict | Written: `generate_market_brief`, `handle_errors`; Read: UI / CLI |
| `market_brief_markdown` | `Optional[str]` | Rendered Markdown brief | Written: `generate_market_brief`, `handle_errors`; Read: UI / CLI |
| `error_messages` | `Annotated[list[str], operator.add]` | Accumulated non-fatal warnings/errors | Written: any node; Read: `generate_market_brief`, `handle_errors` |
| `run_notes` | `Annotated[list[str], operator.add]` | Chronological execution audit log | Written: all nodes; Read: `generate_market_brief`, `handle_errors` |
| `fatal_error` | `Optional[str]` | Fatal error string routing to `handle_errors` | Written: `intake_request`; Read: `route_after_intake`, `handle_errors` |

---

## 6. Human-in-the-Loop, Tool Calling & Analysis Details

- **HITL Pause & Resume:** When `check_request_clarity` sets `is_request_clear=False`, execution routes to `clarify_request`, which calls LangGraph `interrupt(...)`. `MemorySaver` snapshots the full state under `config={"configurable": {"thread_id": ...}}`. When the UI or CLI submits `graph.invoke(Command(resume=answers), config=config)`, execution resumes inside `clarify_request` from that exact checkpoint without restarting from `intake_request`. *Limitation:* `MemorySaver` is in-memory, so restarting the Python/Streamlit process clears active paused threads (swap to `SqliteSaver` or `PostgresSaver` for durable restarts).
- **Tool Calling:** `search_jobs` in [src/tools/jobs_api.py](file:///c:/Users/sailo/OneDrive/Documents/Desktop/Joveo%20Project/src/tools/jobs_api.py) is decorated with `@tool`, bound to the LLM via `model.bind_tools([search_jobs])`, and executed through LangGraph's `ToolNode([search_jobs])`, returning `ToolMessage` results back to the model.
- **Confidence Thresholds:**
  - **High:** `>= 20` supporting postings with consistent evidence.
  - **Medium:** `8–19` supporting postings or partial pay disclosure.
  - **Low:** `< 8` supporting postings or thin/incomplete evidence.
- **Salary Hygiene:** Excludes Adzuna ML-predicted salaries (`salary_is_predicted == "1"`), excludes unknown/missing periods without guessing, separates `annual` / `monthly` / `hourly` and currencies, requires `>= 3` comparable postings for median and middle 50% percentiles, and never invents FX conversion rates.

---

## 7. Folder Structure

```text
talent-market-scout-agent/
├── app.py                      # Streamlit web UI connected to LangGraph
├── run_scout.py                # CLI runner for interactive or scripted runs
├── requirements.txt            # Compatible Python dependencies
├── .env.example                # Environment variable template (no secrets)
├── .gitignore
├── README.md
├── src/
│   ├── config.py               # Env configuration + LLM provider & fallback factory
│   ├── state.py                # TypedDict MarketScoutState & BatchAnalysisState
│   ├── schemas.py              # Pydantic v2 models (MarketBrief, SalarySummary, etc.)
│   ├── tools/
│   │   └── jobs_api.py         # Adzuna API client + @tool search_jobs
│   ├── services/
│   │   ├── search_service.py   # Clarity, SearchPlan, and bind_tools + ToolNode loop
│   │   └── analysis_service.py # Demand metrics, batch Send analysis, brief synthesis
│   ├── graph/
│   │   ├── nodes.py            # All graph nodes including interrupt() & Store
│   │   ├── routing.py          # Conditional edges & Send fan-out
│   │   └── workflow.py         # StateGraph assembly + MemorySaver + InMemoryStore
│   └── utils/
│       ├── deduplication.py    # ID, URL, and (title, company, location) dedupe
│       ├── salary.py           # Period-safe & currency-safe compensation statistics
│       ├── skills.py           # Synonym normalization & once-per-posting counting
│       └── formatting.py       # MarketBrief -> Markdown renderer
├── samples/
│   ├── clear_request/          # Sample Run 1 ("Data Analyst, Bangalore")
│   └── ambiguous_request/      # Sample Run 2 ("Engineer, Texas")
├── tests/                      # Automated pytest suite
└── docs/
    ├── technical_writeup.md    # 1-page architecture & failure-mode write-up
    └── demo_script.md          # 2–3 minute demo walkthrough script
```

---

## 8. Setup, Installation & Running

### Prerequisites
- Python 3.11+
- A Google Gemini API key (`GOOGLE_API_KEY`) or OpenAI API key (`OPENAI_API_KEY`)
- Free Adzuna Jobs API credentials (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`) from `https://developer.adzuna.com/`

### Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and fill in your credentials (`GOOGLE_API_KEY`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`). Never commit `.env`.

### Run the Streamlit Web UI

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Run from CLI (or Reproduce Sample Runs)

Clear request:
```powershell
.\.venv\Scripts\python.exe run_scout.py "Data Analyst, Bangalore" --out samples/clear_request
```

Ambiguous request (interactive pause & resume):
```powershell
.\.venv\Scripts\python.exe run_scout.py "Engineer, Texas" --out samples/ambiguous_request
```

### Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 9. Known Limitations

1. **In-memory checkpointer & store:** `MemorySaver` and `InMemoryStore` reset if the Python/Streamlit process restarts. Production deployment should use `SqliteSaver` or `PostgresSaver`.
2. **Snippet-length job descriptions:** Adzuna's public search API often returns truncated descriptions rather than full job pages, so skills listed only deeper in a full JD may be undercounted.
3. **No live FX conversion:** If disclosed salaries appear in a different currency than requested, the agent reports the observed currency rather than inventing exchange rates.
4. **Heuristic skill dictionary:** Deterministic skill matching ensures strict once-per-posting counting and variant normalization, though niche domain tools outside the dictionary rely on the LLM batch extraction summary.
