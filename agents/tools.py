"""Tools used by the AI Travel Planner."""
import json
from datetime import datetime, timezone
import requests
from langchain_core.tools import tool
from core.rules import (
    compute_budget_metrics,
    evaluate_review_requirements,
    get_budget_tier,
)
from infra.config import get_settings

TIMEOUT = 10
MAX_SNIPPET_CHARS = 250
MAX_NEARBY_PLACES = 5
HEADERS = {"User-Agent": "ai-travel-planner-agent/1.0"}
CATEGORY_ALIASES = {
    "attraction": "tourism.attraction,tourism.sights",
    "attractions": "tourism.attraction,tourism.sights",
    "museum": "entertainment.museum",
    "restaurant": "catering.restaurant",
    "restaurants": "catering.restaurant",
    "food": "catering.restaurant",
    "cafe": "catering.cafe",
}

@tool
def search_web(query: str) -> str:
    """Search travel information, attractions, restaurants, prices, and official transport links."""
    if key := get_settings().tavily_api_key:
        try:
            r = requests.post(
                "https://api.tavily.com/search",
                json={"api_key": key, "query": query, "max_results": 3},
                timeout=TIMEOUT,
            )
            r.raise_for_status()
            results = r.json().get("results", [])
            if results:
                return "\n".join(
                    f"- {x.get('title') or 'Result'}: {(x.get('content') or '')[:MAX_SNIPPET_CHARS]} (URL: {x.get('url') or ''})"
                    for x in results
                )
        except Exception:
            pass
    # Fallback Search
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "No results found."
        return "\n".join(
            f"- {x.get('title') or 'Result'}: {(x.get('body') or '')[:MAX_SNIPPET_CHARS]} (URL: {x.get('href') or ''})"
            for x in results
        )
    except Exception as e:
        return f"Search failed: {e}"

@tool
def search_nearby_places(
    latitude: float,
    longitude: float,
    categories: list[str],
    radius_m: int = 5000,
    limit: int = 5,
) -> str:
    """Find nearby places using Geoapify (e.g. tourism.attraction, tourism.sights, catering.restaurant, catering.cafe)."""
    key = get_settings().geoapify_api_key
    if not key:
        return json.dumps({"error": "Geoapify API key is missing; use search_web instead."})

    normalized = [
        CATEGORY_ALIASES.get(c.strip().lower(), c.strip())
        for c in categories
        if c.strip()
    ]
    if not normalized:
        return json.dumps({"error": "At least one category is required."})

    try:
        r = requests.get(
            "https://api.geoapify.com/v2/places",
            params={
                "categories": ",".join(normalized),
                "filter": f"circle:{longitude},{latitude},{radius_m}",
                "limit": max(1, min(limit, MAX_NEARBY_PLACES)),
                "apiKey": key,
            },
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        places = []
        for feature in r.json().get("features", []):
            props = feature.get("properties", {})
            name = props.get("name")
            if not name:
                continue
            lat, lon = props.get("lat"), props.get("lon")
            item = {
                "name": name,
                "address": props.get("formatted"),
                "latitude": lat,
                "longitude": lon,
                "source_url": f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}"
                if lat is not None and lon is not None
                else None,
                "is_verified": True,
            }
            if website := props.get("website"):
                item["website"] = website
            places.append(item)
        places = places[:MAX_NEARBY_PLACES]
        return json.dumps(places) if places else "No places found."
    except Exception as e:
        return json.dumps({"error": f"Place search failed: {e}"})

@tool
def geocode_places(place_names: list[str]) -> str:
    """Get coordinates and OpenStreetMap links for attractions, restaurants, or destinations."""
    key = get_settings().geoapify_api_key
    results_out: list[dict] = []

    for name in place_names:
        found = None
        if key:
            try:
                r = requests.get(
                    "https://api.geoapify.com/v1/geocode/search",
                    params={"text": name, "limit": 1, "format": "json", "apiKey": key},
                    timeout=TIMEOUT,
                )
                r.raise_for_status()
                results = r.json().get("results", [])
                if results:
                    p = results[0]
                    lat, lon = float(p["lat"]), float(p["lon"])
                    found = {
                        "name": p.get("formatted", name),
                        "latitude": lat,
                        "longitude": lon,
                        "provider": "geoapify",
                        "source_url": f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}",
                        "is_verified": True,
                    }
            except Exception:
                pass

        if found is None:
            try:
                r = requests.get(
                    "https://nominatim.openstreetmap.org/search",
                    params={"q": name, "format": "json", "limit": 1},
                    headers=HEADERS,
                    timeout=TIMEOUT,
                )
                r.raise_for_status()
                results = r.json()
                if results:
                    p = results[0]
                    lat, lon = float(p["lat"]), float(p["lon"])
                    found = {
                        "name": p.get("display_name", name),
                        "latitude": lat,
                        "longitude": lon,
                        "provider": "nominatim",
                        "source_url": f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}",
                        "is_verified": True,
                    }
                else:
                    found = {"name": name, "error": "Location not found", "is_verified": False}
            except Exception as e:
                found = {"name": name, "error": str(e), "is_verified": False}

        results_out.append(found)

    return json.dumps(results_out)

@tool
def calculate_trip_budget(
    budget: float,
    verified_cost: float,
    days: int,
    travelers: int,
    risk_level: str = "low",
    currency: str = "USD",
) -> str:
    """Calculate deterministic trip cost, budget tier, and review requirements from verified costs only."""
    if budget <= 0 or verified_cost < 0 or days <= 0 or travelers <= 0:
        return json.dumps({"error": "Invalid budget, cost, days, or travelers."})

    if risk_level not in ("low", "medium", "high"):
        return json.dumps({"error": "Invalid risk level."})

    metrics = compute_budget_metrics(budget, verified_cost, days, travelers)
    status = "feasible" if metrics["is_within_budget"] else "over_budget"
    reason, review = evaluate_review_requirements(
        float(metrics["remaining_budget"]), status, risk_level
    )

    return json.dumps({
        "verified_cost": round(verified_cost, 2),
        "metrics": metrics,
        "status": status,
        "budget_tier": get_budget_tier(budget, days, travelers, currency),
        "reason": reason,
        "need_human_review": review,
    })

@tool
def get_current_datetime() -> str:
    """Get the current UTC date and time."""
    return datetime.now(timezone.utc).isoformat()