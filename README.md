# AI Travel Planning Agent

A multi-agent AI travel planner built with **Python**, **LangChain**, **LangGraph**, **Groq**, and **Pydantic**. It takes a trip request (`destination`, `days`, `budget`, `travelers`, `interests`, and optional `start_date`, `currency`, `notes`), delegates research and scheduling across three specialist agents, runs deterministic budget calculations in pure Python, and returns a validated `TravelPlanResult`.

> **Important:** This is a planning assistant, **not** a booking or payment platform. It does not make reservations, process payments, claim live availability, or calculate transportation routes, distances, travel times, or fares.

---

## How It Works

A **Supervisor** (`travel_supervisor`) orchestrates **three specialist agents** in order using `output_mode="last_message"` (passing concise summaries between agents instead of raw tool logs) with repeat-delegation protection (`_block_repeat_handoff`):

1. **Research Agent (`research_agent`)**
   - Geocodes the destination with `geocode_places`.
   - Discovers up to 5 attractions with `search_nearby_places` (or falls back to `search_web` if Geoapify is unavailable).
   - Verifies details, source URLs, external booking links, and real ticket prices via `search_web` (marks missing prices as `"price unavailable"`).
   - Looks up one reliable official transportation authority or public transport website URL for the destination country.
2. **Food Agent (`food_agent`)**
   - Reuses coordinates from prior findings (or calls `geocode_places`).
   - Finds up to 5 nearby restaurants and cafés using `search_nearby_places` (with `search_web` fallback).
   - Verifies details, source URLs, and real menu/meal prices via `search_web` (marks missing prices as `"price unavailable"`).
3. **Itinerary Agent (`itinerary_agent`)**
   - Receives the concise summaries from `research_agent` and `food_agent`.
   - Calls `get_current_datetime` when `start_date` is not specified.
   - Builds a realistic day-by-day itinerary and calls `calculate_trip_budget` using **verified attraction and food prices only** (transportation stays separate from the budget).
   - Ends with a **Transportation** section stating that transportation planning is not included and sharing the verified official external transport link (or stating it is unavailable).

The Supervisor captures the actual `calculate_trip_budget` tool output via a lightweight callback (`_ToolCapture`), validates and recomputes `BudgetMetrics` against `TripInput` (returning `status="budget_unavailable"` if the tool fails or is skipped), and enforces transportation exclusion in Python (`_apply_transport_policy`).

For targeted questions or itinerary edits (using `history`), the Supervisor delegates only to the needed worker(s).

---

## Technologies Used

- **Python** (3.12)
- **Pydantic v2** & **`pydantic-settings`** — Data validation and centralized `.env` configuration
- **LangChain** & **LangGraph** (`create_agent`, `langgraph-supervisor`) — Multi-agent orchestration
- **LLM Provider:** **Groq Cloud** (`langchain-groq`)
- **Observability:** **LangSmith** (optional tracing configured in `infra/llm.py`)
- **Web Search:** **Tavily Search API** (`TAVILY_API_KEY`) with free **DuckDuckGo (`ddgs`)** fallback
- **Places & Geocoding:** **Geoapify Places & Geocoding API** (`GEOAPIFY_API_KEY`) with free **OpenStreetMap Nominatim** geocoding fallback
- **HTTP & Utilities:** `requests`, `python-dotenv`

---

## Architecture

```text
main.py (--case 0..3) / Python caller
   │
   ▼
TripInput (core/models.py)
   │
   ▼
run_travel_planner(trip, llm=None, history=None)   [agents/supervisor.py]
   ├── Uses get_groq_llm() [infra/llm.py] & get_settings() [infra/config.py]
   ▼
travel_supervisor  (langgraph-supervisor, output_mode="last_message")
   ├── 1. research_agent   [search_web, geocode_places, search_nearby_places]
   ├── 2. food_agent       [search_web, geocode_places, search_nearby_places]
   └── 3. itinerary_agent  [calculate_trip_budget, get_current_datetime]
                                      │
                                      ▼
                             core/rules.py (pure Python budget math & review rules)
   │
   ▼
TravelPlanResult (trip, budget, plan, trace, run_id)   [core/models.py]
```

- **Deterministic logic is separated from LLM reasoning:** All budget totals (including a 10% contingency rate), remaining budget, per-day/per-person costs, budget tier, and human-review flags live in `core/rules.py`.
- **Execution tracing:** Every message and tool call returned by the Supervisor graph is recorded as `AgentStepTrace` items in `result.trace`.

---

## Main Features

- Destination and attraction research (capped at 5 results per `search_nearby_places` call) with coordinates and OpenStreetMap links.
- Nearby restaurant and local food recommendations with source URLs.
- Realistic day-by-day itinerary generation.
- Deterministic budget calculations using verified real prices only (missing prices flagged as `"price unavailable"`, and skipped/failed tool calls flagged as `"budget_unavailable"`).
- Currency-aware budget tiers (`budget` / `mid-range` / `luxury` for `USD`; `unknown` for other currencies without arbitrary exchange rates).
- Python-enforced transportation exclusion with a disclaimer and verified official external authority link when available.
- Automatic provider fallbacks (Tavily → DuckDuckGo, Geoapify Geocoding → Nominatim).
- Structured, JSON-serializable `TravelPlanResult` output ready for future API/frontend integration.

---

## Project Structure

```text
Milestone2-TravelPlannerAgent/
├── agents/
│   ├── __init__.py
│   ├── supervisor.py     # Supervisor graph, policies, tracing, run_travel_planner()
│   ├── tools.py          # @tool functions (search, places, geocoding, budget, datetime)
│   └── workers.py        # create_workers() for research_agent, food_agent, itinerary_agent
├── core/
│   ├── __init__.py
│   ├── models.py         # Pydantic models (TripInput, BudgetMetrics, TravelPlan, etc.)
│   └── rules.py          # Deterministic Python budget tiers, metrics, and review rules
├── data/
│   ├── policies.json     # Concise travel-planning policy reference
│   └── sample_cases.json # 4 sample TripInput cases for local CLI runs
├── infra/
│   ├── __init__.py
│   ├── config.py         # Centralized .env settings loader (get_settings)
│   └── llm.py            # Shared Groq LLM factory & LangSmith setup (get_groq_llm)
├── main.py               # CLI entrypoint (python main.py --case <index>)
├── .env.example          # Environment variable template (no real keys)
├── .gitignore            # Excludes .env, venv/, __pycache__/, .pytest_cache/
├── requirements.txt      # Project runtime dependencies
└── README.md
```

---

## Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your API keys:
   ```bash
   copy .env.example .env
   ```
   Variables defined in `.env.example` (loaded via `infra/config.py`):
   - `GROQ_API_KEY` *(required)* — Your Groq Cloud API key.
   - `GROQ_MODEL` *(default: `openai/gpt-oss-120b`)* & `GROQ_TEMPERATURE` *(default: `0.0`)*.
   - `TAVILY_API_KEY` *(optional)* — Tavily web search; falls back to free DuckDuckGo (`ddgs`) if unset or failing.
   - `GEOAPIFY_API_KEY` *(optional)* — Geoapify Places & Geocoding; geocoding falls back to free OpenStreetMap Nominatim if unset or failing.
   - `LANGSMITH_TRACING` *(default: `false`)*, `LANGSMITH_API_KEY`, `LANGSMITH_ENDPOINT`, `LANGSMITH_PROJECT` *(optional)*.
   - `MAX_AGENT_STEPS` *(default: `12`)* & `APP_ENV` *(default: `local`)* *(optional)*.

   > Never commit your `.env` file or share your API keys.

---

## How to Run

**Run a sample case from the command line (`--case` accepts `0` to `3`):**
```bash
python main.py --case 0
```

**Or call the planner directly from Python:**
```python
from agents.supervisor import run_travel_planner
from core.models import TripInput

trip = TripInput(
    destination="Rome, Italy",
    days=2,
    budget=450.0,
    currency="USD",
    travelers=1,
    interests="history and local food",
)

result = run_travel_planner(trip)
print(result.model_dump_json(indent=2))
```

---

## Limitations

- Does **not** book flights, hotels, attractions, or restaurants.
- Does **not** process payments or verify live ticket/table availability.
- Does **not** calculate transportation routes, distances, travel times, or fares (only provides a verified external authority link when available).
- No web backend (FastAPI) or frontend UI is included in this repository yet.
- Budget tier thresholds (`$100` economy, `$250` mid-range per person/day in `core/rules.py`) apply only to `USD` trips; non-USD currencies return `"unknown"` without currency conversion.
- Without `GEOAPIFY_API_KEY`, `search_nearby_places` cannot run and agents rely on `search_web`.
- Live execution speed and quotas depend on your Groq tier (free-tier on-demand limits apply to `RPM`/`TPM`/`RPD`).