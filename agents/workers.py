"""Specialist discovery agents managed by discovery_supervisor."""
import json
import math
import re
from typing import Annotated, Sequence, TypedDict
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from agents.tools import build_google_maps_url, lookup_places, search_web

_BOLD_NAME_RE = re.compile(r"^\s*(?:[-*]|\d+\.)?\s*\*\*([^*\n]+)\*\*", re.MULTILINE)
_FIELD_RE = re.compile(r"^-\s*(Destination|Place Interests|Food Preference|Notes):\s*(.+)$", re.MULTILINE)
_COORDS_RE = re.compile(r"query=(-?\d+\.\d+),(-?\d+\.\d+)")
_GENERIC_FOOD_TOKENS = {
    "a", "an", "the", "and", "of", "in", "at", "local", "traditional", "authentic", "classic",
    "famous", "popular", "best", "budget", "cheap", "street", "food", "egyptian", "stand",
    "stall", "cart", "kiosk", "vendor", "truck", "shop", "spot", "place", "restaurant", "cafe",
    "bakery", "eatery", "diner", "bistro", "kitchen", "grill", "sandwich", "sandwiches",
    "kibda", "kebda", "liver", "falafel", "taameya", "ta'ameya", "ful", "foul", "koshary",
    "koshari", "kebab", "kebabs", "shawarma", "seafood", "fish", "desserts", "dessert",
    "pastry", "pastries", "breakfast", "lunch", "dinner", "brunch", "snack", "snacks",
}
_OVERLAP_STOP_TOKENS = {
    "the", "of", "in", "and", "at", "de", "la", "le", "museum", "musee", "temple",
    "palace", "citadel", "pillar", "column", "park", "garden", "restaurant", "village", "qaryat",
}
_NAME_PREFIX_TOKENS = {"el", "al", "abou", "abu", "ibn", "bin"}

class _WorkerState(TypedDict):
    messages: Annotated[Sequence[AnyMessage], add_messages]

PLACES_PROMPT = """You are places_agent in the AI Travel Discovery Assistant.
Recommend up to 5 real, distinct, currently open attractions in the requested destination using ONLY the provided web search results.
Rules:
- Attractions and places only (no restaurants, cafes, or food places).
- Use each site's clean, official name without parentheticals or subtitles.
- Never list sub-structures or monuments of the same complex as separate entries (e.g., Pompey's Pillar and the Serapeum are one site).
- Describe only accessible visitor experiences supported by the search results; do not imply palace interiors are open or freely accessible unless stated (e.g., for Montazah, focus on the gardens and palace exterior).
- Do not guess details or include prices, estimated costs, fees, unsupported affordability claims, addresses, source URLs, maps links, or citations.
- Prefer fewer well-supported attractions over adding uncertain ones.
- Do not add intro/outro text or extra bold headings.
Format per place:
**Place name**
Short, accurate description (1-2 sentences) grounded in the search results."""

FOOD_PROMPT = """You are food_agent in the AI Travel Discovery Assistant.
Recommend up to 5 real, specifically named restaurants, cafes, or food businesses located in the requested destination using ONLY the provided web search results.
Rules:
- Food and drink businesses only (no tourist attractions or museums).
- Every name must be a real, identifiable business name — NEVER use generic categories or stall descriptions (e.g., "Kibda Sandwich Stand", "Local Falafel Shop", "Street Food Stall").
- Only include a venue if the search results clearly place it (or a branch) in the requested destination; never include a venue located in another city or backed only by a single questionable listing.
- Do not claim a business is currently open or operating unless the search results explicitly confirm it.
- Do not list the same restaurant twice under English and transliterated names (e.g., Balbaa Village and Qaryat Balbaa Restaurant refer to the same brand; keep one unless listing distinct named branches).
- Describe each business using ONLY its actual cuisine, specialties, and offerings stated in the search results; never guess or stereotype a restaurant's menu or invent branches, addresses, or details.
- Prefer fewer verified businesses over adding uncertain ones.
- Do not include prices, estimated costs, unsupported affordability claims (e.g., "budget-friendly", "cheap", "affordable", "inexpensive"), menus, addresses, source URLs, maps links, or citations.
- Do not add intro/outro text or extra bold headings.
Format per spot:
**Restaurant or food place name**
Short, accurate description (1-2 sentences) grounded in the search results."""

def _name_tokens(name: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", name.lower()) if len(t) >= 2}

def _is_generic_food_name(name: str) -> bool:
    tokens = _name_tokens(name)
    return not tokens or tokens <= _GENERIC_FOOD_TOKENS

def _extract_coords(url: str) -> tuple[float, float] | None:
    if m := _COORDS_RE.search(url or ""):
        return float(m.group(1)), float(m.group(2))
    return None

def _close_coords(c1: tuple[float, float] | None, c2: tuple[float, float] | None, max_km: float = 0.08) -> bool:
    if not (c1 and c2):
        return False
    p1, p2 = math.radians(c1[0]), math.radians(c2[0])
    dp, dl = math.radians(c2[0] - c1[0]), math.radians(c2[1] - c1[1])
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a)) <= max_km

def _supported_by_search(name: str, search_results: str, destination: str = "", min_sources: int = 2) -> bool:
    """Require at least `min_sources` distinct snippet lines linking the venue to the destination."""
    city_toks = _name_tokens(destination.split(",")[0]) if destination else set()
    name_toks = _name_tokens(name) - _OVERLAP_STOP_TOKENS - _NAME_PREFIX_TOKENS - city_toks
    if not name_toks or not search_results:
        return False
    needed = max(1, (len(name_toks) + 1) // 2)
    hits = sum(
        1 for line in search_results.splitlines()
        if (lt := _name_tokens(line))
        and (not city_toks or (city_toks & lt))
        and sum(1 for tok in name_toks if tok in lt) >= needed
    )
    return hits >= min_sources

def _attach_maps_links(text: str, destination: str, kind: str, search_results: str = "") -> str:
    """Keep venues unless generic, duplicate, confirmed outside destination, or unsupported."""
    matches = list(_BOLD_NAME_RE.finditer(text))
    if not matches:
        return ""
    raw_names = [m.group(1).strip(" :—-") for m in matches]
    unique_names = list(dict.fromkeys(n for n in raw_names if n))[:5]
    if not unique_names:
        return ""

    try:
        entries = json.loads(lookup_places.invoke({"place_names": unique_names, "destination": destination}))
    except Exception:
        entries = []
    entry_by_name = {
        e["name"].lower(): e
        for e in (entries if isinstance(entries, list) else [])
        if isinstance(e, dict) and e.get("name")
    }

    blocks: list[str] = []
    kept_tokens: list[set[str]] = []
    kept_coords: list[tuple[float, float] | None] = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        name = match.group(1).strip(" :—-")
        if kind == "food" and _is_generic_food_name(name):
            print(f"[Verify][{kind}] Rejected '{name}': generic food name", flush=True)
            continue
        entry = entry_by_name.get(name.lower()) or {}
        if entry.get("outside_destination"):
            print(f"[Verify][{kind}] Rejected '{name}': confirmed outside {destination}", flush=True)
            continue
        if entry.get("verified_location") and entry.get("map_url"):
            url = entry["map_url"]
        elif _supported_by_search(name, search_results, destination):
            url = entry.get("map_url") or build_google_maps_url(name, destination)
            print(f"[Verify][{kind}] Kept '{name}': unverified coords, corroborated by >=2 search sources (using Maps search link)", flush=True)
        else:
            print(f"[Verify][{kind}] Rejected '{name}': unverified coords and <2 corroborating search sources", flush=True)
            continue
        tokens = _name_tokens(name) - _OVERLAP_STOP_TOKENS
        coords = _extract_coords(url) if entry.get("verified_location") else None
        if any(
            (tokens and kt and (tokens <= kt or kt <= tokens))
            or (kind == "places" and _close_coords(coords, kc))
            for kt, kc in zip(kept_tokens, kept_coords)
        ):
            print(f"[Verify][{kind}] Rejected '{name}': duplicate or overlapping site", flush=True)
            continue
        kept_tokens.append(tokens)
        kept_coords.append(coords)
        lines = [
            ln for ln in text[match.start():end].strip().splitlines()
            if not ln.lstrip(" -*\t").lower().startswith("map:")
        ]
        lines.append(f"Map: [View on Google Maps]({url})")
        blocks.append("\n".join(lines).strip())
    return "\n\n".join(b for b in blocks if b)

def _make_specialist(llm: BaseChatModel, name: str, prompt: str, kind: str):
    def _run(state: _WorkerState) -> dict:
        fields = next(
            (dict(_FIELD_RE.findall(str(m.content))) for m in state["messages"] if isinstance(m, HumanMessage)),
            {},
        )
        dest = fields.get("Destination", "").strip()
        if not dest:
            return {"messages": [AIMessage(content="", name=name)]}

        pref_key = "Place Interests" if kind == "places" else "Food Preference"
        pref = fields.get(pref_key, "").strip()
        notes = fields.get("Notes", "").strip()
        query = (
            f"top {pref or 'tourist'} attractions in {dest}"
            if kind == "places"
            else f"best {pref or 'local food and restaurants'} in {dest}"
        )

        search_results = str(search_web.invoke(query)).strip()
        if not search_results or search_results == "No results found." or search_results.startswith("Search failed:"):
            return {"messages": [AIMessage(content="", name=name)]}

        details = [f"Destination: {dest}", f"{pref_key}: {pref or 'Any popular options'}"]
        if notes:
            details.append(f"Notes: {notes}")
        details.append(f"\nWeb search results:\n{search_results}")

        reply = llm.invoke([SystemMessage(content=prompt), HumanMessage(content="\n".join(details))])
        text = str(reply.content).strip() if isinstance(reply, AIMessage) else str(reply).strip()
        return {"messages": [AIMessage(content=_attach_maps_links(text, dest, kind, search_results) if text else "", name=name)]}

    graph = StateGraph(_WorkerState)
    graph.add_node(name, _run)
    graph.add_edge(START, name)
    graph.add_edge(name, END)
    return graph.compile(name=name)

def create_workers(llm: BaseChatModel) -> list:
    """Create and return places_agent and food_agent."""
    return [
        _make_specialist(llm, "places_agent", PLACES_PROMPT, "places"),
        _make_specialist(llm, "food_agent", FOOD_PROMPT, "food"),
    ]