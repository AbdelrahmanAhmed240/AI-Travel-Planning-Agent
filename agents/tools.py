"""Fast web search and place lookup tools for the AI Travel Discovery Assistant."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import re
import threading
import time
import unicodedata
from urllib.parse import urlencode
import requests
from langchain_core.tools import tool
from infra.config import get_settings

TIMEOUT, NOMINATIM_BUDGET_SECONDS, MAX_WEB_RESULTS, MAX_SNIPPET_CHARS, MAX_PLACES = (2, 4), 3.5, 5, 400, 5
MAX_PLACE_DISTANCE_KM, WEB_CACHE_TTL_SECONDS, WEB_CACHE_MAX_ENTRIES, GEOCODE_CACHE_MAX_ENTRIES = 60.0, 300, 64, 256
HEADERS = {"User-Agent": "ai-travel-discovery-assistant/1.0"}
_BROAD_AREA_TYPES = {"country", "state", "county", "city", "town", "village", "municipality", "postcode"}
_IGNORED_MATCH_TOKENS = {
    "the", "of", "in", "at", "and", "de", "du", "da", "la", "le", "les", "des", "au", "aux", "el", "al",
    "museum", "musee", "cafe", "restaurant", "hotel", "bakery", "patisserie", "shop", "bar", "bistro",
    "brasserie", "palace", "palais", "tower", "tour", "park", "parc", "garden", "jardin", "church", "temple",
    "shrine", "square", "place", "cathedral", "house", "maison", "center", "centre", "fountain", "fontana",
    "chapel", "cappella", "mosque", "citadel", "bazaar", "market", "souk", "pyramid", "pyramids", "ruins",
    "forum", "basilica", "abbey", "castle", "chateau", "fort", "bridge", "plaza", "piazza", "street", "road",
    "tearoom", "pizzeria", "trattoria", "osteria", "gelateria", "ramen", "sushi", "koshary", "koshari",
    "grill", "kitchen", "coffee", "roasters",
}
_EMPTY_METRICS: dict[str, int | float] = {
    "tool_calls": 0, "external_requests": 0, "external_seconds": 0.0,
    "web_search_seconds": 0.0, "place_lookup_seconds": 0.0, "cache_hits": 0,
}
_TOOL_METRICS, _GEOCODE_CACHE, _WEB_CACHE = dict(_EMPTY_METRICS), {}, {}
_METRICS_LOCK, _CACHE_LOCK, _NOMINATIM_LOCK, _TLS = threading.Lock(), threading.Lock(), threading.Lock(), threading.local()

def _get_session() -> requests.Session:
    if not hasattr(_TLS, "session"):
        _TLS.session = requests.Session()
    return _TLS.session

def _error_reason(exc: Exception) -> str:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return f"HTTP {status}" if status is not None else type(exc).__name__

def _bump(**deltas: int | float) -> None:
    with _METRICS_LOCK:
        for k, v in deltas.items():
            _TOOL_METRICS[k] += v

def reset_tool_metrics() -> None:
    """Reset tool and external request metrics for a fresh run."""
    with _METRICS_LOCK:
        _TOOL_METRICS.update(_EMPTY_METRICS)

def get_tool_metrics() -> dict[str, int | float]:
    """Return a snapshot of tool and external request metrics."""
    with _METRICS_LOCK:
        return {**_TOOL_METRICS, **{k: round(_TOOL_METRICS[k], 2) for k in ("external_seconds", "web_search_seconds", "place_lookup_seconds")}}

def _cache_get(cache: dict, key, *, ttl: float | None = None):
    with _CACHE_LOCK:
        val = cache.get(key)
        if val is None or (ttl is not None and time.monotonic() >= val[0]):
            cache.pop(key, None) if val is not None else None
            return None
        result = val[1] if ttl is not None else dict(val)
    _bump(cache_hits=1)
    return result

def _cache_put(cache: dict, key, value, max_entries: int, *, ttl: float | None = None) -> None:
    with _CACHE_LOCK:
        if len(cache) >= max_entries:
            cache.pop(next(iter(cache)), None)
        cache[key] = (time.monotonic() + ttl, value) if ttl is not None else dict(value)

def build_google_maps_url(place_name: str, destination: str = "", latitude: float | None = None, longitude: float | None = None) -> str:
    """Build a Google Maps URL using coordinates when available, else a full search query."""
    if latitude is not None and longitude is not None:
        return f"https://www.google.com/maps/search/?api=1&query={float(latitude):.6f},{float(longitude):.6f}"
    base, dest = " ".join((place_name or "").split()), " ".join((destination or "").split())
    query = f"{base}, {dest}" if dest and dest.lower() not in base.lower() and base else (dest if dest and not base else base)
    return f"https://www.google.com/maps/search/?{urlencode({'api': '1', 'query': query})}"

def _normalize_tokens(text: str) -> list[str]:
    ascii_text = "".join(c for c in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(c)).lower()
    return [t for t in re.findall(r"[a-z0-9]+", ascii_text) if len(t) >= 2]

def _is_exact_place_match(requested: str, destination: str, matched_name: str) -> bool:
    """Return True only when distinctive tokens of the requested venue match the geocoded name."""
    req, match = _normalize_tokens(requested), _normalize_tokens(matched_name)
    if not req or not match:
        return False
    dest_set = set(_normalize_tokens(destination))
    non_dest = [t for t in req if t not in dest_set] or req
    distinctive = [t for t in non_dest if t not in _IGNORED_MATCH_TOKENS] or non_dest
    hits = sum(any(rt == mt or (len(rt) >= 5 and len(mt) >= 5 and rt[:5] == mt[:5]) for mt in match) for rt in distinctive)
    return hits / len(distinctive) >= 0.75

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin(math.radians(lat2 - lat1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 12742.0 * math.asin(math.sqrt(a))

def _candidate_in_destination(provider: str, candidate: dict, lat: float, lon: float, destination: str, dest_anchor: dict | None) -> bool:
    """Reject geocoding matches outside the requested destination country or radius."""
    addr_text = candidate.get("formatted" if provider == "geoapify" else "display_name", "")
    cand_cc = (candidate.get("country_code", "") if provider == "geoapify" else (candidate.get("address") or {}).get("country_code", "")).strip().lower()
    if dest_anchor:
        anchor_cc = (dest_anchor.get("country_code") or "").strip().lower()
        if (anchor_cc and cand_cc and anchor_cc != cand_cc) or ("lat" in dest_anchor and "lon" in dest_anchor and _haversine_km(dest_anchor["lat"], dest_anchor["lon"], lat, lon) > MAX_PLACE_DISTANCE_KM):
            return False
        return True
    dest_tokens = [t for t in _normalize_tokens(destination) if len(t) >= 3]
    return not dest_tokens or bool(set(dest_tokens) & set(_normalize_tokens(addr_text)))

def _fetch_geo(query: str, key: str, limit: int, *, dest_anchor: dict | None = None, log_fallback: bool = False) -> tuple[str, list[dict]]:
    """Query Geoapify first, falling back to Nominatim when unkeyed or on error."""
    session = _get_session()
    if key:
        t0 = time.perf_counter()
        try:
            params: dict = {"text": query, "limit": limit, "format": "json", "lang": "en", "apiKey": key}
            if dest_anchor and "lat" in dest_anchor and "lon" in dest_anchor:
                params["bias"] = f"proximity:{dest_anchor['lon']},{dest_anchor['lat']}"
            r = session.get("https://api.geoapify.com/v1/geocode/search", params=params, timeout=TIMEOUT)
            r.raise_for_status()
            return "geoapify", r.json().get("results", [])
        except Exception as exc:
            if log_fallback:
                print(f"[Tools] Geoapify geocode failed ({_error_reason(exc)}); falling back to Nominatim...", flush=True)
        finally:
            _bump(external_requests=1, external_seconds=time.perf_counter() - t0)
    with _NOMINATIM_LOCK:
        t0 = time.perf_counter()
        try:
            params = {"q": query, "format": "json", "limit": limit, "addressdetails": 1, "accept-language": "en"}
            if dest_anchor and dest_anchor.get("country_code"):
                params["countrycodes"] = dest_anchor["country_code"]
            r = session.get("https://nominatim.openstreetmap.org/search", params=params, headers=HEADERS, timeout=TIMEOUT)
            r.raise_for_status()
            res = r.json()
            return "nominatim", res if isinstance(res, list) else []
        except Exception as exc:
            return "error", [{"error": _error_reason(exc)}]
        finally:
            _bump(external_requests=1, external_seconds=time.perf_counter() - t0)

def _geocode_destination_anchor(destination: str, key: str) -> dict | None:
    norm_dest = " ".join((destination or "").strip().lower().split())
    if not norm_dest:
        return None
    cache_key = ("__dest__", bool(key), norm_dest)
    if (cached := _cache_get(_GEOCODE_CACHE, cache_key)) is not None:
        return cached
    provider, results = _fetch_geo(destination, key, 1)
    if provider == "geoapify" and not results:
        provider, results = _fetch_geo(destination, "", 1)
    if provider in ("geoapify", "nominatim") and results:
        p = results[0]
        cc = p.get("country_code") if provider == "geoapify" else (p.get("address") or {}).get("country_code")
        anchor = {"lat": float(p["lat"]), "lon": float(p["lon"]), "country_code": str(cc or "").lower()}
        _cache_put(_GEOCODE_CACHE, cache_key, anchor, GEOCODE_CACHE_MAX_ENTRIES)
        return anchor
    return None

def _pick_geo_candidate(provider: str, candidates: list[dict], match_target: str, destination: str, cache_key: tuple, dest_anchor: dict | None = None) -> dict | None:
    """Select the first valid non-broad candidate within destination bounds."""
    addr_field, saw_outside = "formatted" if provider == "geoapify" else "display_name", False
    for p in candidates:
        if (p.get("result_type") in _BROAD_AREA_TYPES) if provider == "geoapify" else (p.get("addresstype") in _BROAD_AREA_TYPES or p.get("class") == "boundary"):
            continue
        matched_name = p.get("name") or p.get(addr_field, match_target)
        if match_target and not _is_exact_place_match(match_target, destination, matched_name):
            continue
        lat, lon = float(p["lat"]), float(p["lon"])
        if not _candidate_in_destination(provider, p, lat, lon, destination, dest_anchor):
            saw_outside = True
            continue
        result = {"map_url": build_google_maps_url(matched_name, destination, lat, lon), "verified_location": True}
        if cache_key[0]:
            _cache_put(_GEOCODE_CACHE, cache_key, result, GEOCODE_CACHE_MAX_ENTRIES)
        return result
    return {"error": "Outside destination", "outside_destination": True} if saw_outside else None

def _geocode_one(name: str, key: str, match_target: str, destination: str, allow_network: bool = True, dest_anchor: dict | None = None) -> dict:
    norm = lambda s: " ".join(s.strip().lower().split())
    cache_key = (norm(name), bool(key), f"{norm(match_target)}|{norm(destination)}")
    if cache_key[0] and (cached := _cache_get(_GEOCODE_CACHE, cache_key)) is not None:
        return cached
    if not allow_network:
        return {"error": "Lookup budget exceeded"}
    provider, results = _fetch_geo(name, key, 3, dest_anchor=dest_anchor, log_fallback=True)
    if provider == "error":
        return results[0]
    if not results:
        return {"error": "Exact place not found in destination" if provider == "geoapify" else "Location not found"}
    return _pick_geo_candidate(provider, results, match_target, destination, cache_key, dest_anchor) or {"error": "Exact place not found in destination"}

@tool
def lookup_places(place_names: list[str], destination: str) -> str:
    """Return Google Maps URLs for specific places or food spots in a destination."""
    _bump(tool_calls=1)
    t_stage = time.perf_counter()
    try:
        raw_names = place_names.split(",") if isinstance(place_names, str) else list(place_names)
        names = list(dict.fromkeys(str(x).strip() for x in raw_names if str(x).strip()))[:MAX_PLACES]
        if not names:
            return json.dumps({"error": "Provide at least one place name."}, separators=(",", ":"))
        dest, api_key = (destination or "").strip(), get_settings().geoapify_api_key
        anchor = _geocode_destination_anchor(dest, api_key) if dest else None

        def _one(place: str) -> dict:
            allow_net = bool(api_key) or (time.perf_counter() - t_stage) <= NOMINATIM_BUDGET_SECONDS
            geo = _geocode_one(f"{place}, {dest}" if dest else place, api_key, place, dest, allow_net, anchor)
            ok = "error" not in geo
            return {
                "name": place, "map_url": geo["map_url"] if ok else build_google_maps_url(place, dest),
                "verified_location": ok, "outside_destination": False if ok else bool(geo.get("outside_destination")),
            }

        if api_key and len(names) > 1:
            with ThreadPoolExecutor(max_workers=len(names)) as pool:
                lookups = list(pool.map(_one, names))
        else:
            lookups = [_one(p) for p in names]
        return json.dumps(lookups, separators=(",", ":"))
    finally:
        _bump(place_lookup_seconds=time.perf_counter() - t_stage)

@tool
def search_web(query: str) -> str:
    """Search for destination places or restaurants matching user preferences."""
    _bump(tool_calls=1)
    t_stage = time.perf_counter()
    try:
        key, effective = get_settings().tavily_api_key, query.strip()
        ql = effective.lower()
        if "dessert" in ql and not any(w in ql for w in ("patisserie", "bakery", "chocolatier")):
            effective = f"{effective} patisseries bakeries chocolatiers dessert shops"
        norm_q = " ".join(effective.lower().split())
        cache_key = (norm_q, bool(key))
        if (cached := _cache_get(_WEB_CACHE, cache_key, ttl=WEB_CACHE_TTL_SECONDS)) is not None:
            return cached
        fmt = lambda rs, ck: "\n".join(f"- {(x.get('title') or 'Result').strip()}: {' '.join((x.get(ck) or '').split())[:MAX_SNIPPET_CHARS]}" for x in rs)

        if key:
            t0 = time.perf_counter()
            try:
                r = _get_session().post(
                    "https://api.tavily.com/search",
                    json={"api_key": key, "query": effective, "max_results": MAX_WEB_RESULTS, "search_depth": "basic", "include_answer": False},
                    timeout=TIMEOUT,
                )
                r.raise_for_status()
                if results := r.json().get("results", []):
                    out = fmt(results, "content")
                    if norm_q:
                        _cache_put(_WEB_CACHE, cache_key, out, WEB_CACHE_MAX_ENTRIES, ttl=WEB_CACHE_TTL_SECONDS)
                    return out
            except Exception as exc:
                print(f"[Tools] Tavily search failed ({_error_reason(exc)}); falling back to DuckDuckGo...", flush=True)
            finally:
                _bump(external_requests=1, external_seconds=time.perf_counter() - t0)

        from ddgs import DDGS
        t0 = time.perf_counter()
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(effective, max_results=MAX_WEB_RESULTS))
            if not results:
                return "No results found."
            out = fmt(results, "body")
            if norm_q:
                _cache_put(_WEB_CACHE, cache_key, out, WEB_CACHE_MAX_ENTRIES, ttl=WEB_CACHE_TTL_SECONDS)
            return out
        except Exception as exc:
            return f"Search failed: {_error_reason(exc)}"
        finally:
            _bump(external_requests=1, external_seconds=time.perf_counter() - t0)
    finally:
        _bump(web_search_seconds=time.perf_counter() - t_stage)