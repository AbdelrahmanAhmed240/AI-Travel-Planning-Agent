"""Specialist discovery workers managed by discovery_supervisor."""
from langchain.agents import create_agent
from langchain.agents.middleware.tool_call_limit import ToolCallLimitMiddleware
from agents.tools import lookup_places, search_web

PLACES_PROMPT = """You are places_agent in the AI Travel Discovery Assistant.
    Find up to 5 real, distinct attractions that are still in operation and not permanently closed, matching the user's destination and interests.
    Steps:
    1. Call `search_web` once for attractions in the destination.
    2. Call `lookup_places` once with your candidate venue names and exact destination (including country).
    Rules:
    - Attractions and places only (no restaurants, cafes, or food places).
    - Use official names and avoid duplicates or sub-structures of the same complex.
    - Recommend only venues that are still in operation and not permanently closed; they do not have to be open at the exact time of the search (off-hours or temporarily closed sites expected to reopen are fine). Exclude permanently closed sites or branches. Do not claim a venue is operating without supporting evidence; if status is unclear, prefer another option with clearer evidence.
    - Include only places belonging to the requested destination and grounded in the search results. If `lookup_places` returns `outside_destination: true` or `map_url: null`, exclude that venue.
    - Describe only accessible visitor experiences; do not invent details, prices, fees, addresses, or sources.
    - Use ONLY the exact `map_url` returned by `lookup_places`.
    - Do not add intro/outro text. Format each place as:
    **Place name**
    Short description (1-2 sentences).
    Map: [View on Google Maps](map_url)"""

FOOD_PROMPT = """You are food_agent in the AI Travel Discovery Assistant.
    Find up to 5 real, specifically named restaurants, cafes, or food businesses that are still in operation and not permanently closed, matching the user's destination and food preference.
    Steps:
    1. Call `search_web` once for matching restaurants/cafes in the destination.
    2. Call `lookup_places` once with your candidate venue names and exact destination (including country).
    Rules:
    - Food and drink businesses only (no tourist attractions or museums).
    - Never use generic stall descriptions (e.g., "Street Food Stall").
    - Verify the specific branch belongs to the requested destination and is grounded in the search results. If `lookup_places` returns `outside_destination: true` or `map_url: null`, exclude that venue.
    - Recommend only venues that are still in operation and not permanently closed; they do not have to be open at the exact time of the search (off-hours or temporarily closed venues expected to reopen are fine). Exclude permanently closed businesses or branches. Do not claim a venue is operating without supporting evidence; if status is unclear, prefer another option with clearer evidence.
    - Avoid duplicates under English and transliterated names.
    - Describe only cuisine and specialties stated in the search results; do not guess menus, prices, fees, addresses, or sources.
    - Use ONLY the exact `map_url` returned by `lookup_places`.
    - Do not add intro/outro text. Format each spot as:
    **Restaurant or food place name**
    Short description (1-2 sentences).
    Map: [View on Google Maps](map_url)"""


def create_workers(llm):
    """Create and return the places_agent and food_agent workers."""
    places_agent = create_agent(
        model=llm,
        tools=[search_web, lookup_places],
        name="places_agent",
        system_prompt=PLACES_PROMPT,
        middleware=[
            ToolCallLimitMiddleware(tool_name="search_web", run_limit=1),
            ToolCallLimitMiddleware(tool_name="lookup_places", run_limit=1),
        ],
    )
    food_agent = create_agent(
        model=llm,
        tools=[search_web, lookup_places],
        name="food_agent",
        system_prompt=FOOD_PROMPT,
        middleware=[
            ToolCallLimitMiddleware(tool_name="search_web", run_limit=1),
            ToolCallLimitMiddleware(tool_name="lookup_places", run_limit=1),
        ],
    )
    return [places_agent, food_agent]