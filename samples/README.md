# Live Sample Runs

Both assessment sample runs were executed end-to-end against live **Google Gemini (`gemini-3.5-flash-lite`)** and **Adzuna Jobs API** responses:

1. **Clear Request (`samples/clear_request/`):** `"Find Data Analyst jobs in Bangalore."`
   - Skipped clarification pause, fetched 50 real postings (213 reported by Adzuna), and produced:
     - `samples/clear_request/questions_and_answers.md`
     - `samples/clear_request/market_brief.json`
     - `samples/clear_request/market_brief.md`

2. **Ambiguous Request (`samples/ambiguous_request/`):** `"Find engineers in Texas."`
   - Paused at `clarify_request` via LangGraph `interrupt()`, asked 2 targeted questions, resumed on the same `thread_id` via `Command(resume=...)` with `"Software Engineer"` and `"Austin, Texas"`, fetched 50 real postings (1,060 reported by Adzuna), and produced:
     - `samples/ambiguous_request/questions_and_answers.md`
     - `samples/ambiguous_request/market_brief.json`
     - `samples/ambiguous_request/market_brief.md`
