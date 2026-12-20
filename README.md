# AI Travel Discovery Assistant

An AI-powered travel discovery assistant that helps users discover interesting places and local food in a destination based on their personal preferences. Built with Python, LangChain, LangGraph, `langgraph_supervisor`, Groq, and Pydantic.

> **Note:** This project is focused strictly on discovering places and local food. It is **not** an itinerary planner, budget calculator, transportation planner, or booking platform.

---

## Features

- Discover popular attractions and interesting places tailored to the user's interests.
- Find local dishes, restaurants, cafes, and pastry shops tailored to food preferences (or famous local specialties when no preference is given).
- Support discovering places only, food only, or both in a single request.
- Include short descriptions, relevance explanations, addresses, OpenStreetMap map URLs when available, source URLs, and ticket or meal prices when reliably available.
- Clearly mark missing or unverified pricing as `"Price unavailable"` instead of inventing details.

---

## Multi-Agent Architecture

The system uses a supervisor-worker workflow with `discovery_supervisor` coordinating two specialist agents:

- **`discovery_supervisor`** — Delegates to `places_agent`, `food_agent`, or both depending on `request_type`, then finishes with a brief confirmation.
- **`places_agent`** — Uses `search_web` and `search_nearby_places` to recommend 3–5 places matching the destination and user interests.
- **`food_agent`** — Uses `search_web` and `search_nearby_places` to recommend 3–5 local dishes, restaurants, cafes, or pastry shops matching the destination and food preference.

```mermaid
flowchart TD
    U["User Request (DiscoveryInput)"] --> S["discovery_supervisor"]
    S -->|"request_type: places or both"| P["places_agent"]
    S -->|"request_type: food or both"| F["food_agent"]
    P -->|"search_web / search_nearby_places"| S
    F -->|"search_web / search_nearby_places"| S
    S --> R["DiscoveryResult (Places & Food Recommendations)"]
```

---

## Project Structure

```text
.
├── agents/
│   ├── __init__.py       # Package description
│   ├── supervisor.py     # discovery_supervisor, build_discovery_graph(), run_discovery_assistant()
│   ├── tools.py          # search_web and search_nearby_places tools (with Overpass fallback)
│   └── workers.py        # places_agent and food_agent definitions
├── core/
│   ├── __init__.py       # Package description
│   └── models.py         # DiscoveryInput, DiscoveryResponse, AgentStepTrace, DiscoveryResult
├── data/
│   └── sample_cases.json # Sample DiscoveryInput cases (Paris, Rome, Tokyo, Cairo)
├── infra/
│   ├── __init__.py       # Package description
│   ├── config.py         # Centralized .env settings via pydantic-settings
│   └── llm.py            # Shared Groq LLM factory and LangSmith setup
├── main.py               # CLI entrypoint
├── Dockerfile            # Python 3.12 container image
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
- **LangChain** & **LangGraph** (`create_agent`)
- **`langgraph_supervisor`** (`create_supervisor`)
- **Groq** (`langchain-groq`)
- **Pydantic v2** & **`pydantic-settings`**
- **Search providers:** Tavily API (`TAVILY_API_KEY`) with free DuckDuckGo (`ddgs`) fallback
- **Location providers:** Geoapify API (`GEOAPIFY_API_KEY`) with OpenStreetMap Nominatim geocoding and Overpass nearby-places fallbacks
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

4. **Add your `GROQ_API_KEY` to `.env`:**
   Set `GROQ_API_KEY=<your-groq-api-key>` inside `.env`. All other API keys (`TAVILY_API_KEY`, `GEOAPIFY_API_KEY`, `LANGSMITH_API_KEY`) are optional. Never commit `.env`.

5. **Run the application:**
   ```bash
   python main.py
   ```

---

## Environment Variables

All environment variables are loaded centrally in `infra/config.py`:

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | Yes | `""` | Groq Cloud API key |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Groq model identifier |
| `GROQ_TEMPERATURE` | No | `0.0` | LLM temperature (`0.0` = deterministic) |
| `GROQ_MAX_RETRIES` | No | `3` | Maximum retries on transient Groq errors (handled in `infra/llm.py`) |
| `GROQ_TIMEOUT` | No | `30` | Request timeout in seconds |
| `TAVILY_API_KEY` | No | `""` | Tavily web search key (falls back to DuckDuckGo if unset or failing) |
| `GEOAPIFY_API_KEY` | No | `""` | Geoapify key for nearby search and geocoding (falls back to OpenStreetMap Nominatim and Overpass) |
| `LANGSMITH_TRACING` | No | `false` | Enable or disable LangSmith tracing |
| `LANGSMITH_API_KEY` | No | `""` | LangSmith API key |
| `LANGSMITH_ENDPOINT` | No | `https://api.smith.langchain.com` | LangSmith API endpoint |
| `LANGSMITH_PROJECT` | No | `ai-travel-discovery-assistant` | Project name in LangSmith |
| `MAX_AGENT_STEPS` | No | `16` | LangGraph recursion limit |

---

## Usage

Run the default sample case (Case `0` — Paris, France):

```bash
python main.py --case 0
```

Run any of the included sample cases (`0` = Paris, `1` = Rome, `2` = Tokyo, `3` = Cairo):

```bash
python main.py --case 1
python main.py --case 2
python main.py --case 3
```

Request only places or only food for a sample case:

```bash
python main.py --case 0 --only places
python main.py --case 0 --only food
```

Run using Docker Compose:

```bash
docker compose build
docker compose up --abort-on-container-exit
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

---

## Example Output

*The output below is an illustrative example showing the expected CLI format, not a live search result.*

```text
=== Places Recommendations ===
- Example Museum Name
  - Description: Historic art and cultural museum in central Paris.
  - Why it matches: Directly matches interests in history and museums.
  - Address: Example street address, Paris
  - Map URL: https://www.openstreetmap.org/?mlat=48.8566&mlon=2.3522
  - Ticket price: Price unavailable
  - Source: https://example.com/museum

=== Food Recommendations ===
- Example Pastry Shop
  - Famous dishes: Croissant, macaron, mille-feuille
  - Description: Well-known local patisserie offering classic French pastries.
  - Why it matches: Directly matches the dessert food preference.
  - Address: Example street address, Paris
  - Map URL: https://www.openstreetmap.org/?mlat=48.8566&mlon=2.3522
  - Price: Price unavailable
  - Source: https://example.com/pastry-shop
```

---

## Limitations

- Search quality and coverage depend on the configured providers (`TAVILY_API_KEY`, `GEOAPIFY_API_KEY`) and free fallbacks (DuckDuckGo, OpenStreetMap Nominatim, OpenStreetMap Overpass).
- Ticket and meal prices may not be publicly available and are labeled `"Price unavailable"`.
- Recommendations do not guarantee current opening hours, menus, or availability.
- The assistant does not generate itineraries, calculate budgets, plan transportation, or make bookings.

---

## Tracing

Optional LangSmith tracing is configured in `infra/llm.py` (`configure_langsmith()`). To enable tracing, set `LANGSMITH_TRACING=true` and provide `LANGSMITH_API_KEY` in `.env`. By default, runs are logged under the LangSmith project `ai-travel-discovery-assistant` (configurable via `LANGSMITH_PROJECT`).