"""Specialist worker agents managed by Supervisor."""
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from agents.tools import (
    calculate_trip_budget,
    geocode_places,
    get_current_datetime,
    search_nearby_places,
    search_web,
)

def create_workers(llm: BaseChatModel) -> list:
    """Create specialist travel worker agents with focused tools and prompts."""

    research_agent = create_agent(
        model=llm,
        tools=[search_web, geocode_places, search_nearby_places],
        name="research_agent",
        system_prompt="""
        You are research_agent. Find 3-5 relevant attractions and one official public transport authority website URL.
        - Call geocode_places once for the destination, then search_nearby_places once (maximum 5 results; fall back to search_web if unavailable).
        - Use at most 2 focused search_web calls for real ticket prices and source URLs, plus 1 search_web call for an official country/city public transport authority website.
        - Geocode only places missing coordinates. Avoid redundant tool calls.
        - Return a concise summary with names, coordinates, verified prices (or "price unavailable"), source URLs, and a line: "Official Transport URL: <verified_url or unavailable>".
        Never recommend transport passes, fares, routes, or apps. Never invent places, prices, opening hours, addresses, URLs, or live availability.
        """,
    )

    food_agent = create_agent(
        model=llm,
        tools=[search_web, geocode_places, search_nearby_places],
        name="food_agent",
        system_prompt="""
        You are food_agent. Find 3-5 nearby restaurants and local dishes matching user interests.
        - Reuse attraction coordinates from prior findings (or call geocode_places once).
        - Call search_nearby_places once with catering.restaurant or catering.cafe (maximum 5 results; fall back to search_web if unavailable).
        - Use at most 2 focused search_web calls for real meal prices and source URLs.
        - Geocode only restaurants missing coordinates. Avoid redundant tool calls.
        - Return a concise summary with names, coordinates, verified prices (or "price unavailable"), and source URLs.
        Never invent restaurants, addresses, or fake meal prices.
        """,
    )

    itinerary_agent = create_agent(
        model=llm,
        tools=[calculate_trip_budget, get_current_datetime],
        name="itinerary_agent",
        system_prompt="""
        You are itinerary_agent. Build a realistic day-by-day itinerary using research_agent and food_agent summaries.
        - REQUIRED: Call calculate_trip_budget ONCE before writing the final itinerary, using ONLY verified attraction and food prices (pass verified_cost=0 if none were verified). Exclude all transportation and pass costs.
        - Call get_current_datetime only if the start date is not specified.
        - Include the exact budget calculation output and clearly list items marked "price unavailable".
        - Do NOT include transportation passes, fares, routes, travel times, or transit apps anywhere in the itinerary or next steps.
        - End with: "Transportation: Transportation planning is not included in this itinerary or trip budget." followed by the verified Official Transport URL from research_agent (or state it is unavailable; never invent URLs).
        Never invent attractions, costs, or URLs. Never book automatically or make commitments.
        """,
    )

    return [
        research_agent,
        food_agent,
        itinerary_agent,
    ]