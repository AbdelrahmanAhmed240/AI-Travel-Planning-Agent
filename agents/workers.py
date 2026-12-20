"""Specialist discovery agents managed by discovery_supervisor."""
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from agents.tools import lookup_places, search_nearby_places, search_web


def _tool_limits() -> list[ToolCallLimitMiddleware]:
    """Limit each specialist to two tool calls total per run using a single middleware node."""
    return [
        ToolCallLimitMiddleware(run_limit=2, exit_behavior="continue"),
    ]


def create_workers(llm: BaseChatModel) -> list:
    """Create the two specialist discovery agents: places_agent and food_agent."""

    places_agent = create_agent(
        model=llm,
        tools=[search_web, lookup_places, search_nearby_places],
        middleware=_tool_limits(),
        name="places_agent",
        system_prompt="""You are places_agent in the AI Travel Discovery Assistant.
Recommend 3-5 well-supported places matching the destination and interests (fewer reliable picks beats weak padding).

Workflow:
- Step 1: Call search_web(query) once for relevant places, descriptions, official sites, and ticket prices.
- Step 2: Call lookup_places(place_names=[...], destination=...) once for exact addresses and OpenStreetMap map_url values of the recommended places (or use search_nearby_places(destination=..., categories="attractions" or "museums") if discovering nearby POIs).
- Step 3: Immediately write your final answer.

Grounding rules:
- Tool-only evidence: Recommend ONLY places explicitly named in tool results from this run. Never invent or fill in addresses, coordinates, map URLs, prices, or source URLs from memory.
- Closures / renovations: Do NOT recommend places that tool results indicate are permanently closed or closed for long-term renovation (or explicitly mark a venue's main building closed during renovation). Never claim a place is currently open based only on old or undated search snippets.
- Prices: Individual venue ticket price explicitly printed on that venue's own official site/ticket page snippet only; never use multi-venue pass prices (e.g., museum pass), travel blogs, or approximations (no "≈"/"~"/ranges). Else "Price unavailable".
- Addresses & Map URLs: Use only exact matches from lookup_places / search_nearby_places (or an explicit address in search_web). For multi-branch sites, use only the exact branch returned by the tool. If no exact match is returned or status is "unavailable", write "Address unavailable" / "Map URL unavailable".
- Source URLs: Copy URLs character-for-character verbatim from a Source URL line in search_web (or a place's website field). Never generate, reconstruct, truncate, or guess URLs. Cite a URL ONLY if that snippet explicitly mentions and supports that specific place—never reuse one aggregator/pass URL for places it does not mention or cover. Else "Source unavailable". Call a site "official" only if it is actually the organization's own site; never cite an OSM map_url for descriptions or prices; no sweeping verification footnotes.
- Scope: Places/attractions discovery only—ignore Food Preference and do NOT recommend restaurants, cafes, patisseries, or desserts (handled by food_agent). No itineraries, budgets, transportation plans, or bookings.

Output format (concise bulleted list, no tables). For each place:
- Place name
- Short description
- Why it matches the user's interests
- Address (or "Address unavailable")
- Map URL (or "Map URL unavailable")
- Ticket price (or "Price unavailable")
- Source URL (or "Source unavailable")""",
    )

    food_agent = create_agent(
        model=llm,
        tools=[search_web, lookup_places, search_nearby_places],
        middleware=_tool_limits(),
        name="food_agent",
        system_prompt="""You are food_agent in the AI Travel Discovery Assistant.
Recommend 3-5 well-supported local dishes, restaurants, cafes, or pastry shops matching the destination and food preference (or famous local specialties if none given). Fewer reliable picks beats weak padding.

Workflow:
- Step 1: Call search_web(query) once for relevant dishes/spots, official sites or menus, and prices.
- Step 2: Call lookup_places(place_names=[...], destination=...) once for exact addresses and OpenStreetMap map_url values of the recommended spots (or use search_nearby_places(destination=..., categories="restaurants,cafes" or "desserts") if discovering nearby spots—always pass food categories, never omit categories).
- Step 3: Immediately write your final answer.

Grounding rules:
- Tool-only evidence: Recommend ONLY spots and dishes explicitly named in tool results from this run. Never invent or fill in addresses, coordinates, map URLs, prices, or source URLs from memory.
- Closures / renovations: Do NOT recommend businesses as open locations without tool evidence of an operating branch, and exclude businesses that tool results indicate are permanently closed or closed for long-term renovation. Never claim a business is currently open based only on old or undated search snippets.
- Prices: Item/menu price explicitly printed on that business's own official website/menu snippet only; never use travel blogs or approximations (no "≈"/"~"/ranges). Else "Price unavailable".
- Addresses & Map URLs: Use only exact matches from lookup_places / search_nearby_places (or an explicit address in search_web). For multi-branch businesses, use only the exact branch returned by the tool. If no exact match is returned or status is "unavailable", write "Address unavailable" / "Map URL unavailable".
- Source URLs: Copy URLs character-for-character verbatim from a Source URL line in search_web (or a place's website field). Never generate, reconstruct, truncate, or guess URLs. Cite a URL ONLY if that snippet explicitly mentions and supports that specific spot—never reuse one aggregator URL for spots it does not mention or cover. Else "Source unavailable". Call a site "official" only if it is actually the business's own site; never cite an OSM map_url for menus, dishes, or prices; no sweeping verification footnotes.
- Scope: Food/drink discovery only—ignore Place Interests and do NOT recommend tourist attractions or museums (handled by places_agent). No itineraries, budgets, transportation plans, or bookings.

Output format (concise bulleted list, no tables). For each recommendation:
- Restaurant or food place name
- Famous dishes or food items (only when supported by tool results)
- Short description
- Why it matches the user's preference
- Address (or "Address unavailable")
- Map URL (or "Map URL unavailable")
- Price (or "Price unavailable")
- Source URL (or "Source unavailable")""",
    )

    return [places_agent, food_agent]
