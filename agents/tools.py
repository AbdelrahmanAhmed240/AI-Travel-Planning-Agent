"""Web search and nearby-place tools used by the AI Travel Discovery Assistant."""
import json
import re
import threading
import time
import unicodedata
import requests
from langchain_core.tools import tool
from infra.config import get_settings

TIMEOUT = 8
MAX_SNIPPET_CHARS = 350
MAX_NEARBY_PLACES = 5
OVERPASS_MAX_RADIUS = 2500
HEADERS = {"User-Agent": "ai-travel-discovery-assistant/1.0"}
_BROAD_GEOAPIFY_TYPES = {"country", "state", "county", "city", "postcode"}
_BROAD_NOMINATIM_TYPES = {
    "country",
    "state",
    "county",
    "city",
    "town",
    "village",
    "municipality",
    "postcode",
}
_IGNORED_MATCH_TOKENS = {
    "the", "of", "in", "at", "and", "de", "du", "da", "la", "le", "les", "des",
    "au", "aux", "el", "al",
    "museum", "musee", "cafe", "restaurant", "hotel", "bakery", "patisserie",
    "shop", "bar", "bistro", "brasserie", "palace", "palais", "tower", "tour",
    "park", "parc", "garden", "jardin", "church", "temple", "shrine", "square",
    "place", "cathedral", "house", "maison", "center", "centre",
}
CATEGORY_ALIASES = {
    "attraction": "tourism.attraction,tourism.sights",
    "attractions": "tourism.attraction,tourism.sights",
    "museum": "entertainment.museum",
    "museums": "entertainment.museum",
    "restaurant": "catering.restaurant",
    "restaurants": "catering.restaurant",
    "food": "catering.restaurant",
    "cafe": "catering.cafe",
    "cafes": "catering.cafe",
    "desserts": "catering.cafe",
}

def _error_reason(exc: Exception) -> str:
    """Return HTTP status code or exception type without leaking request URLs/keys."""
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    return f"HTTP {status}" if status is not None else type(exc).__name__

_METRICS_LOCK = threading.Lock()
_TOOL_METRICS = {"tool_calls": 0, "external_requests": 0, "external_seconds": 0.0}

def reset_tool_metrics() -> None:
    """Reset tool and external request metrics for a fresh run."""
    with _METRICS_LOCK:
        _TOOL_METRICS["tool_calls"] = 0
        _TOOL_METRICS["external_requests"] = 0
        _TOOL_METRICS["external_seconds"] = 0.0

def get_tool_metrics() -> dict[str, int | float]:
    """Return a snapshot of tool and external request metrics."""
    with _METRICS_LOCK:
        return {
            "tool_calls": _TOOL_METRICS["tool_calls"],
            "external_requests": _TOOL_METRICS["external_requests"],
            "external_seconds": round(_TOOL_METRICS["external_seconds"], 2),
        }

def _record_tool_call() -> None:
    with _METRICS_LOCK:
        _TOOL_METRICS["tool_calls"] += 1

def _record_external(elapsed: float) -> None:
    with _METRICS_LOCK:
        _TOOL_METRICS["external_requests"] += 1
        _TOOL_METRICS["external_seconds"] += elapsed

_GEOCODE_CACHE: dict[tuple[str, bool, bool], dict] = {}
_GEOCODE_LOCK = threading.Lock()

def _geocode_one(name: str, key: str, exact_place: bool = False) -> dict:
    """Geocode a single place via Geoapify with a Nominatim fallback."""
    normalized = " ".join(name.strip().lower().split())
    cache_key = (normalized, bool(key), exact_place)
    with _GEOCODE_LOCK:
        if normalized and cache_key in _GEOCODE_CACHE:
            return dict(_GEOCODE_CACHE[cache_key])

        if key:
            t0 = time.perf_counter()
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
                    is_broad = exact_place and (p.get("result_type") in _BROAD_GEOAPIFY_TYPES)
                    if not is_broad:
                        lat, lon = float(p["lat"]), float(p["lon"])
                        formatted = p.get("formatted", name)
                        result = {
                            "name": formatted,
                            "matched_name": p.get("name") or formatted,
                            "address": formatted,
                            "latitude": lat,
                            "longitude": lon,
                            "provider": "geoapify",
                            "map_url": f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}",
                        }
                        if normalized:
                            _GEOCODE_CACHE[cache_key] = dict(result)
                        return result
            except Exception as exc:
                print(
                    f"[Tools] Geoapify geocode failed ({_error_reason(exc)}); falling back to Nominatim...",
                    flush=True,
                )
            finally:
                _record_external(time.perf_counter() - t0)

        t0 = time.perf_counter()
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
                is_broad = exact_place and (
                    p.get("addresstype") in _BROAD_NOMINATIM_TYPES
                    or p.get("class") == "boundary"
                )
                if is_broad:
                    return {"name": name, "error": "Exact place not found (only broad area matched)"}
                lat, lon = float(p["lat"]), float(p["lon"])
                display_name = p.get("display_name", name)
                result = {
                    "name": display_name,
                    "matched_name": p.get("name") or display_name,
                    "address": display_name,
                    "latitude": lat,
                    "longitude": lon,
                    "provider": "nominatim",
                    "map_url": f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}",
                }
                if normalized:
                    _GEOCODE_CACHE[cache_key] = dict(result)
                return result
            return {"name": name, "error": "Location not found"}
        except Exception as exc:
            return {"name": name, "error": _error_reason(exc)}
        finally:
            _record_external(time.perf_counter() - t0)

def _normalize_tokens(text: str) -> list[str]:
    decomposed = unicodedata.normalize("NFKD", text or "")
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    return [tok for tok in re.findall(r"[a-z0-9]+", ascii_text) if len(tok) >= 2]

def _tokens_match(req_tok: str, match_tok: str) -> bool:
    if req_tok == match_tok:
        return True
    return len(req_tok) >= 5 and len(match_tok) >= 5 and req_tok[:5] == match_tok[:5]

def _is_exact_place_match(requested: str, destination: str, matched_name: str) -> bool:
    """Return True only when distinctive tokens of the requested venue match the geocoded name."""
    req_tokens = _normalize_tokens(requested)
    if not req_tokens:
        return False
    dest_tokens = set(_normalize_tokens(destination))
    non_dest = [t for t in req_tokens if t not in dest_tokens] or req_tokens
    distinctive = [t for t in non_dest if t not in _IGNORED_MATCH_TOKENS] or non_dest
    match_tokens = _normalize_tokens(matched_name)
    if not match_tokens:
        return False
    matched_count = sum(
        1 for rt in distinctive if any(_tokens_match(rt, mt) for mt in match_tokens)
    )
    return matched_count / len(distinctive) >= 0.75

@tool
def lookup_places(place_names: list[str], destination: str) -> str:
    """Look up exact addresses, coordinates, and OpenStreetMap map URLs for specific places or businesses in a destination."""
    _record_tool_call()
    raw_names = place_names.split(",") if isinstance(place_names, str) else list(place_names)
    unique_names: list[str] = []
    seen: set[str] = set()
    for raw in raw_names:
        cleaned = str(raw).strip()
        key_name = cleaned.lower()
        if cleaned and key_name not in seen:
            seen.add(key_name)
            unique_names.append(cleaned)
        if len(unique_names) >= MAX_NEARBY_PLACES:
            break

    if not unique_names:
        return json.dumps({"error": "Provide at least one place name."})

    dest = (destination or "").strip()
    api_key = get_settings().geoapify_api_key
    lookups: list[dict] = []
    for place in unique_names:
        query = f"{place}, {dest}" if dest else place
        geo = _geocode_one(query, api_key, exact_place=True)
        if "error" in geo:
            lookups.append(
                {
                    "requested_name": place,
                    "status": "unavailable",
                    "address": "Address unavailable",
                    "map_url": "Map URL unavailable",
                    "error": geo["error"],
                }
            )
        elif not _is_exact_place_match(place, dest, geo["matched_name"]):
            lookups.append(
                {
                    "requested_name": place,
                    "status": "unavailable",
                    "address": "Address unavailable",
                    "map_url": "Map URL unavailable",
                    "error": f"No exact venue match (closest result: {geo['matched_name']})",
                }
            )
        else:
            lookups.append(
                {
                    "requested_name": place,
                    "matched_name": geo["matched_name"],
                    "address": geo["address"],
                    "latitude": geo["latitude"],
                    "longitude": geo["longitude"],
                    "map_url": geo["map_url"],
                }
            )
    return json.dumps(lookups)

def _format_web_results(results: list[dict], content_key: str, url_key: str) -> str:
    lines: list[str] = []
    for x in results:
        title = (x.get("title") or "Result").strip()
        raw_snippet = " ".join((x.get(content_key) or "").split())
        snippet = raw_snippet[:MAX_SNIPPET_CHARS]
        url = (x.get(url_key) or "").strip()
        entry = f"- {title}\n  Snippet: {snippet}"
        if url:
            entry += f"\n  Source URL: {url}"
        lines.append(entry)
    return "\n".join(lines)

@tool
def search_web(query: str) -> str:
    """Search the web for destination places, local food, restaurants, prices, and source URLs."""
    _record_tool_call()
    if key := get_settings().tavily_api_key:
        t0 = time.perf_counter()
        try:
            r = requests.post(
                "https://api.tavily.com/search",
                json={"api_key": key, "query": query, "max_results": 4},
                timeout=TIMEOUT,
            )
            r.raise_for_status()
            results = r.json().get("results", [])
            if results:
                return _format_web_results(results, "content", "url")
        except Exception as exc:
            print(
                f"[Tools] Tavily search failed ({_error_reason(exc)}); falling back to DuckDuckGo...",
                flush=True,
            )
        finally:
            _record_external(time.perf_counter() - t0)

    from ddgs import DDGS

    t0 = time.perf_counter()
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=4))
        if not results:
            return "No results found."
        return _format_web_results(results, "body", "href")
    except Exception as exc:
        return f"Search failed: {_error_reason(exc)}"
    finally:
        _record_external(time.perf_counter() - t0)

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_TAGS = {
    "tourism.attraction": (("tourism", "attraction"),),
    "tourism.sights": (("historic", "monument"), ("tourism", "viewpoint")),
    "entertainment.museum": (("tourism", "museum"),),
    "catering.restaurant": (("amenity", "restaurant"),),
    "catering.cafe": (("amenity", "cafe"),),
}

def _search_overpass_places(
    latitude: float,
    longitude: float,
    categories: list[str],
    radius_m: int,
    place_limit: int,
) -> list[dict]:
    """Search nearby places using the public OpenStreetMap Overpass API."""
    tag_pairs: list[tuple[str, str]] = []
    for cat in categories:
        for pair in OVERPASS_TAGS.get(cat, ()):
            if pair not in tag_pairs:
                tag_pairs.append(pair)
    if not tag_pairs:
        tag_pairs = [("tourism", "attraction")]

    radius = min(max(1, int(radius_m)), OVERPASS_MAX_RADIUS)
    clauses = "".join(
        f'nwr["{k}"="{v}"]["name"](around:{radius},{latitude},{longitude});'
        for k, v in tag_pairs
    )
    query = f"[out:json][timeout:7];({clauses});out center {max(place_limit * 3, 15)};"

    t0 = time.perf_counter()
    try:
        r = requests.post(
            OVERPASS_URL,
            data={"data": query},
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        payload = r.json()
    finally:
        _record_external(time.perf_counter() - t0)
    if not isinstance(payload, dict) or not isinstance(payload.get("elements"), list):
        raise ValueError("Malformed Overpass response")

    places: list[dict] = []
    seen: set[tuple[str, float | None, float | None]] = set()
    for el in payload["elements"]:
        tags = el.get("tags") or {}
        name = str(tags.get("name") or "").strip()
        if not name:
            continue

        center = el.get("center") or {}
        raw_lat = el.get("lat") if el.get("lat") is not None else center.get("lat")
        raw_lon = el.get("lon") if el.get("lon") is not None else center.get("lon")
        try:
            lat = float(raw_lat) if raw_lat is not None else None
            lon = float(raw_lon) if raw_lon is not None else None
        except (TypeError, ValueError):
            lat, lon = None, None

        key_tuple = (
            name.lower(),
            round(lat, 4) if lat is not None else None,
            round(lon, 4) if lon is not None else None,
        )
        if key_tuple in seen:
            continue
        seen.add(key_tuple)

        if full := str(tags.get("addr:full") or "").strip():
            address: str | None = full
        else:
            street = " ".join(
                p for p in (str(tags.get("addr:housenumber") or "").strip(), str(tags.get("addr:street") or "").strip()) if p
            )
            city = " ".join(
                p for p in (str(tags.get("addr:postcode") or "").strip(), str(tags.get("addr:city") or "").strip()) if p
            )
            address = ", ".join(p for p in (street, city) if p) or None

        item: dict = {
            "name": name,
            "address": address,
            "latitude": lat,
            "longitude": lon,
            "map_url": f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}"
            if lat is not None and lon is not None
            else None,
        }
        if website := str(tags.get("website") or tags.get("contact:website") or "").strip():
            item["website"] = website
        places.append(item)
        if len(places) >= place_limit:
            break

    return places

@tool
def search_nearby_places(
    latitude: float = 0.0,
    longitude: float = 0.0,
    categories: str = "tourism.attraction,tourism.sights",
    radius_m: int = 5000,
    limit: int = 5,
    destination: str = "",
) -> str:
    """Find nearby places or restaurants via Geoapify with OpenStreetMap Overpass fallback. Pass destination (geocoded automatically) or latitude/longitude, plus comma-separated categories. Supported categories: attractions, museums, restaurants, food, cafes, desserts."""
    _record_tool_call()
    if isinstance(radius_m, bool) or (isinstance(radius_m, float) and not radius_m.is_integer()):
        return json.dumps({"error": "radius_m must be a positive integer."})
    try:
        radius = int(radius_m)
    except (TypeError, ValueError):
        return json.dumps({"error": "radius_m must be a positive integer."})
    if radius <= 0:
        return json.dumps({"error": "radius_m must be a positive integer."})

    key = get_settings().geoapify_api_key

    dest = destination.strip()
    if dest and latitude == 0.0 and longitude == 0.0:
        geo = _geocode_one(dest, key)
        if "error" in geo:
            return json.dumps({"error": f"Could not geocode '{dest}': {geo['error']}"})
        latitude, longitude = float(geo["latitude"]), float(geo["longitude"])
    elif latitude == 0.0 and longitude == 0.0:
        return json.dumps({"error": "Provide either destination or latitude and longitude."})

    place_limit = max(1, min(int(limit), MAX_NEARBY_PLACES))
    raw_items = categories.split(",") if isinstance(categories, str) else list(categories)
    flat_categories: list[str] = []
    for item in raw_items:
        token = str(item).strip().lower()
        if not token:
            continue
        for part in CATEGORY_ALIASES.get(token, token).split(","):
            cat = part.strip()
            if cat and cat not in flat_categories:
                flat_categories.append(cat)
    if not flat_categories:
        flat_categories = ["tourism.attraction", "tourism.sights"]

    if key:
        t0 = time.perf_counter()
        try:
            r = requests.get(
                "https://api.geoapify.com/v2/places",
                params={
                    "categories": ",".join(flat_categories),
                    "filter": f"circle:{longitude},{latitude},{radius}",
                    "limit": place_limit,
                    "apiKey": key,
                },
                timeout=TIMEOUT,
            )
            r.raise_for_status()
            data = r.json()
            if not isinstance(data, dict) or not isinstance(data.get("features", []), list):
                raise ValueError("Malformed Geoapify response")
            places = []
            seen: set[tuple[str, float | None, float | None]] = set()
            for feature in data.get("features", []):
                props = feature.get("properties", {})
                name = props.get("name")
                if not name:
                    continue
                lat, lon = props.get("lat"), props.get("lon")
                key_tuple = (name.strip().lower(), lat, lon)
                if key_tuple in seen:
                    continue
                seen.add(key_tuple)
                item = {
                    "name": name,
                    "address": props.get("formatted"),
                    "latitude": lat,
                    "longitude": lon,
                    "map_url": f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}"
                    if lat is not None and lon is not None
                    else None,
                }
                if website := props.get("website"):
                    item["website"] = website
                places.append(item)
                if len(places) >= place_limit:
                    break
            if places:
                return json.dumps(places)
            print(
                "[Tools] Geoapify returned no places; falling back to Overpass...",
                flush=True,
            )
        except Exception as exc:
            print(
                f"[Tools] Geoapify nearby search failed ({_error_reason(exc)}); falling back to Overpass...",
                flush=True,
            )
        finally:
            _record_external(time.perf_counter() - t0)

    try:
        places = _search_overpass_places(latitude, longitude, flat_categories, radius, place_limit)
        if not places:
            return "No places found."
        return json.dumps(places)
    except Exception as exc:
        print(
            f"[Tools] Overpass nearby search failed ({_error_reason(exc)}).",
            flush=True,
        )
        return json.dumps({"error": f"Place search failed: {_error_reason(exc)}"})