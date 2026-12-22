# AI Travel Discovery Assistant

An AI-powered travel discovery assistant that helps users discover real places and local food in a destination based on their preferences, complete with Google Maps links. Built with Python, LangGraph, `langgraph_supervisor`, Groq (primary), Google Gemini (automatic fallback), Pydantic, and Streamlit.

> **Note:** This project focuses strictly on discovering places and local food. It is **not** an itinerary planner, budget calculator, transportation planner, or booking platform.

---

## Features

- Discover up to 5 real, distinct attractions tailored to user interests, or up to 5 specifically named restaurants, cafes, and local food spots (places only, food only, or both).
- **Groq primary + Gemini automatic fallback** (`openai/gpt-oss-120b` with `reasoning_effort="low"`, automatically falling back to `gemini-3.5-flash-lite` on errors, timeouts, or HTTP 429 rate limits).
- **Fast single-call specialists:** each specialist runs `search_web` in Python, makes one LLM call to generate grounded recommendations, and runs `lookup_places` in Python to verify and attach Google Maps links (`places=2`, `food=2`, `both=4` logical LLM calls).
- **Geographic validation & deduplication:** validates geocoded coordinates against the requested destination's country and a 60 km radius, separates `outside_destination` from failed lookups, requires multi-source search corroboration (`>= 2` distinct snippet lines) when coordinates cannot be verified, filters generic food labels, and deduplicates overlapping sites/brand variants.
- **Live streaming Streamlit UI (`app.py`):** immediate submit feedback, animated loading cards, real incremental updates via `on_update` (`stream_mode="values"`), categorized multi-select preferences, responsive recommendation cards, and a 5-minute session cache.
- **CLI entrypoint (`main.py`):** runs sample cases with execution traces and per-provider/per-agent timing metrics.

---

## Multi-Agent Architecture

`discovery_supervisor` (built with `langgraph_supervisor.create_supervisor()`) coordinates two specialist agents implemented as single-node LangGraph `StateGraph`s:

- **`discovery_supervisor`** — Handles LLM-based handoffs based on `request_type` (`places`, `food`, or sequential `places` → `food` for `both`). A conditional stop edge (`_after_specialist()`) ends the graph once all requested specialists respond, skipping any redundant final confirmation LLM call.
- **`places_agent`** — Calls `search_web` and `lookup_places` directly in Python around a single LLM call to return grounded attractions with verified or destination-qualified Google Maps links.
- **`food_agent`** — Same single-call pipeline for named restaurants, cafes, and local food businesses, with generic-name filtering and multi-source corroboration for unverified venues.

```mermaid
flowchart TD
    U["User Request (DiscoveryInput)"] --> S["discovery_supervisor"]
    S -->|"places or both (first)"| P["places_agent (search_web → 1 LLM call → lookup_places)"]
    P -->|"both: return to supervisor"| S
    S -->|"food or both (second)"| F["food_agent (search_web → 1 LLM call → lookup_places)"]
    P -->|"places: done"| R["DiscoveryResult"]
    F -->|"food or both: done"| R
```

---

## Project Structure

```text
.
├── agents/
│   ├── __init__.py       # Package description
│   ├── supervisor.py     # discovery_supervisor, _after_specialist(), build_discovery_graph(), run_discovery_assistant()
│   ├── tools.py          # search_web (Tavily/DuckDuckGo) and lookup_places (Geoapify/Nominatim) with caching & bounds checks
│   └── workers.py        # Single-call places_agent and food_agent with verification & deduplication
├── core/
│   ├── __init__.py       # Package description
│   └── models.py         # DiscoveryInput, DiscoveryResponse, AgentStepTrace, DiscoveryResult
├── data/
│   └── sample_cases.json # Sample DiscoveryInput cases (Paris, Rome, Tokyo, Cairo)
├── infra/
│   ├── __init__.py       # Package description
│   ├── config.py         # Centralized .env settings via pydantic-settings
│   └── llm.py            # Groq (primary) + Gemini (fallback) factory, timing metrics, and LangSmith setup
├── app.py                # Streamlit web UI with live streaming and recommendation cards
├── main.py               # CLI entrypoint
├── Dockerfile            # Python 3.12 container image (includes main.py and app.py)
├── docker-compose.yml    # Container service definition
├── .env.example          # Environment variable template (no secrets)
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Tech Stack

- **Python 3.12**
- **LangGraph** & **`langgraph_supervisor`** (`create_supervisor`, `stream_mode="values"`)
- **Groq** (`langchain-groq`) — primary LLM provider
- **Google Gemini** (`langchain-google-genai`) — automatic fallback LLM provider
- **Pydantic v2** & **`pydantic-settings`**
- **Streamlit** — interactive web UI
- **Search providers:** Tavily API (`TAVILY_API_KEY`) with DuckDuckGo (`ddgs`) fallback
- **Geocoding providers:** Geoapify API (`GEOAPIFY_API_KEY`) with OpenStreetMap Nominatim fallback
- **LangSmith** for optional execution tracing
- **Docker** & **Docker Compose**

---

## Setup and Installation

1. **Create and activate a virtual environment:**
   - Windows (PowerShell):
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Create `.env` from `.env.example`:**
   - Windows (PowerShell):
     ```powershell
     Copy-Item .env.example .env
     ```
   - macOS / Linux:
     ```bash
     cp .env.example .env
     ```

4. **Add API keys to `.env`:**
   Set `GROQ_API_KEY` (primary) and optionally `GEMINI_API_KEY` (automatic fallback). `TAVILY_API_KEY`, `GEOAPIFY_API_KEY`, and `LANGSMITH_API_KEY` are optional. Never commit `.env`.

---

## Environment Variables

All settings are loaded centrally in `infra/config.py`:

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | Yes* | `""` | Groq Cloud API key (primary LLM provider) |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Groq model identifier (`reasoning_effort="low"` enabled for `openai/gpt-oss*`) |
| `GROQ_TEMPERATURE` | No | `0.0` | Groq LLM temperature (`0.0` = deterministic) |
| `GROQ_MAX_RETRIES` | No | `2` | Built-in `ChatGroq` retry count |
| `GROQ_TIMEOUT` | No | `20` | Groq request timeout in seconds |
| `GEMINI_API_KEY` | Optional* | `""` | Google AI Studio API key for automatic fallback (free tier supported) |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Gemini fallback model identifier |
| `GEMINI_TEMPERATURE` | No | `None` | Optional Gemini temperature (omitted when `None`) |
| `GEMINI_TIMEOUT` | No | `10` | Gemini request timeout in seconds |
| `TAVILY_API_KEY` | No | `""` | Tavily web search key (falls back to DuckDuckGo if unset or failing) |
| `GEOAPIFY_API_KEY` | No | `""` | Geoapify geocoding key (falls back to OpenStreetMap Nominatim if unset or failing) |
| `LANGSMITH_TRACING` | No | `false` | Enable or disable LangSmith tracing |
| `LANGSMITH_API_KEY` | No | `""` | LangSmith API key |
| `LANGSMITH_ENDPOINT` | No | `https://api.smith.langchain.com` | LangSmith API endpoint |
| `LANGSMITH_PROJECT` | No | `ai-travel-discovery-assistant` | Project name in LangSmith |
| `MAX_AGENT_STEPS` | No | `16` | LangGraph recursion limit |

*\*At least one of `GROQ_API_KEY` or `GEMINI_API_KEY` must be configured.*

---

## Usage

### Streamlit Web UI

```bash
streamlit run app.py
```

Choose **Places Agent**, **Food Agent**, or **Both Agents**, enter a destination, select optional preferences, and click **Discover Recommendations**. Results stream live as each agent completes (for **Both**, Places cards appear while Food is still running).

### CLI

Run any included sample case (`0` = Paris, `1` = Rome, `2` = Tokyo, `3` = Cairo):

```bash
python main.py --case 0
python main.py --case 1
python main.py --case 0 --only places
python main.py --case 0 --only food
```

### Docker Compose

Run the default CLI container:

```bash
docker compose build
docker compose up --abort-on-container-exit
```

To launch the Streamlit UI inside the container:

```bash
docker compose run --rm -p 8501:8501 discovery-assistant streamlit run app.py --server.address=0.0.0.0
```

### Example `DiscoveryInput`

```json
{
  "destination": "Paris, France",
  "interests": "History and museums",
  "food_preference": "Desserts",
  "request_type": "both",
  "notes": ""
}
```

### Example Output Format

*Illustrative example showing the output structure, not a live search result.*

```text
=== Places Recommendations ===
**Louvre Museum**
World-renowned art museum set in a historic royal palace, featuring ancient to 19th-century collections.
Map: [View on Google Maps](https://www.google.com/maps/search/?api=1&query=48.861147,2.338028)

=== Food Recommendations ===
**Pierre Hermé**
Iconic Parisian patisserie known for inventive macarons and signature seasonal pastries.
Map: [View on Google Maps](https://www.google.com/maps/search/?api=1&query=48.845029,2.374223)
```

When exact coordinates cannot be verified (but the venue passes destination-specific multi-source corroboration), the link uses a full destination-qualified Google Maps search query (for example, `Library of Alexandria, Alexandria, Egypt`) rather than invented coordinates.

---

## Limitations

- Recommendation quality and coverage depend on the configured search and geocoding providers (`TAVILY_API_KEY`, `GEOAPIFY_API_KEY`) and free fallbacks (DuckDuckGo, OpenStreetMap Nominatim).
- Results do not guarantee current opening hours, menus, or operating status.
- Unverified venues require corroboration across at least two distinct search-result lines linked to the requested city; venues confirmed outside the destination country or 60 km radius are rejected.
- Prices, fees, addresses, and source citations are intentionally omitted from recommendations.
- The assistant does not generate itineraries, calculate budgets, plan transportation, or make bookings.

---

## Tracing

Optional LangSmith tracing is configured in `infra/llm.py` (`configure_langsmith()`). Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` to log runs under `ai-travel-discovery-assistant` (or your custom `LANGSMITH_PROJECT`).
