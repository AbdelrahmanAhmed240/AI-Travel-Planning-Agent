"""LinkedIn-ready Streamlit UI for the AI Travel Discovery Assistant."""
import html
import inspect
import math
import re
import time
import streamlit as st
from langchain_core.messages import AIMessage

from agents.supervisor import clean_recommendation_lines, run_discovery_assistant
from core.models import DiscoveryInput, DiscoveryResult

RESULT_CACHE_TTL_SECONDS = 300
SUBMIT_COOLDOWN_SECONDS = 10
PLACES_CATEGORIES: dict[str, list[str]] = {
    "History & Culture": [
        "Famous tourist attractions",
        "Historical landmarks",
        "Museums and galleries",
        "Religious and cultural sites",
        "Architecture",
    ],
    "Nature & Outdoors": [
        "Nature and parks",
        "Beaches",
        "Adventure and outdoor activities",
        "Photography spots",
    ],
    "Lifestyle & Vibe": [
        "Shopping areas and markets",
        "Entertainment and nightlife",
        "Hidden gems and less-touristy places",
        "Family-friendly attractions",
        "Free or low-cost attractions",
    ],
}
FOOD_CATEGORIES: dict[str, list[str]] = {
    "Meals & Style": [
        "Breakfast",
        "Lunch",
        "Dinner",
        "Local / traditional food",
        "Street food",
        "Fast food",
        "Fine dining",
        "Cafés and coffee shops",
        "Desserts and bakeries",
        "Popular local spots",
    ],
    "Dietary & Cuisine": [
        "Seafood",
        "Vegetarian",
        "Vegan",
        "Halal",
    ],
    "Budget & Vibe": [
        "Budget-friendly restaurants",
        "Family-friendly restaurants",
    ],
}
AGENT_OPTIONS = {
    "Both Agents": "both",
    "Places Only": "places",
    "Food Only": "food",
}
REQUEST_TYPE_LABELS = {"both": "Places & Food", "places": "Places Only", "food": "Food Only"}
CARD_CONFIG = {
    "places": ("places_result_card", "Places Recommendations", "Places Agent", "dot-places", "badge-places", "No places recommendations were returned for this destination."),
    "food": ("food_result_card", "Food Recommendations", "Food Agent", "dot-food", "badge-food", "No food recommendations were returned for this destination."),
}
COMPASS_SVG = (
    '<svg viewBox="0 0 24 24" width="24" height="24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<circle cx="12" cy="12" r="9.5" stroke="#5EEAD4" stroke-width="1.6"/>'
    '<path d="M15.8 8.2L13.7 13.7L8.2 15.8L10.3 10.3L15.8 8.2Z" '
    'fill="#F08A4B" fill-opacity="0.92" stroke="#FFFFFF" stroke-width="1.1" stroke-linejoin="round"/>'
    '<circle cx="12" cy="12" r="1.2" fill="#0B1F3A"/>'
    '</svg>'
)
HERO_ROUTE_SVG = (
    '<svg class="hero-route-art" viewBox="0 0 360 220" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<circle cx="258" cy="112" r="88" stroke="rgba(255,255,255,0.08)" stroke-width="1"/>'
    '<circle cx="258" cy="112" r="56" stroke="rgba(94,234,212,0.14)" stroke-width="1" stroke-dasharray="4 6"/>'
    '<path d="M40 168C96 108 160 154 214 96C248 60 286 58 326 84" '
    'stroke="rgba(94,234,212,0.34)" stroke-width="1.5" stroke-dasharray="5 6" stroke-linecap="round"/>'
    '<circle cx="40" cy="168" r="4" fill="#F08A4B" fill-opacity="0.8"/>'
    '<circle cx="214" cy="96" r="4.5" fill="#5EEAD4" fill-opacity="0.9"/>'
    '<circle cx="214" cy="96" r="10" stroke="#5EEAD4" stroke-opacity="0.28" stroke-width="1.2"/>'
    '<circle cx="326" cy="84" r="4" fill="#FFFFFF" fill-opacity="0.85"/>'
    '</svg>'
)
MAP_PIN_SVG = (
    '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 21s-6.5-5.6-6.5-10.5a6.5 6.5 0 1 1 13 0C18.5 15.4 12 21 12 21z"/>'
    '<circle cx="12" cy="10.5" r="2.2"/>'
    '</svg>'
)
_BOLD_TITLE_RE = re.compile(r"^\s*(?:[-*]|\d+\.)?\s*\*\*([^*\n]+)\*\*", re.MULTILINE)
_MAP_LINK_RE = re.compile(
    r"(?:Map:\s*)?(?:\[[^\]]*\]\(\s*(https://www\.google\.com/maps/[^\s)]+)\s*\)|(https://www\.google\.com/maps/[^\s<>\"']+))",
    re.IGNORECASE,
)


def _render_html(markup: str) -> None:
    """Render HTML/CSS safely without CommonMark indented-code parsing."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    if hasattr(st, "html"):
        st.html(cleaned)
    else:
        st.markdown(cleaned, unsafe_allow_html=True)


def _discovery_form(key: str):
    """Return a form container so chip toggles do not trigger redundant reruns."""
    params = inspect.signature(st.form).parameters
    return st.form(key=key, **({"border": False} if "border" in params else {}))


def _card_container(key: str):
    if "key" in inspect.signature(st.container).parameters:
        return st.container(key=key)
    return st.container(border=True)


def _get_cached_result(cache_key: tuple) -> DiscoveryResult | None:
    cache: dict = st.session_state.get("discovery_cache", {})
    entry = cache.get(cache_key)
    if entry and time.monotonic() - entry[0] < RESULT_CACHE_TTL_SECONDS and isinstance(entry[1], DiscoveryResult):
        return entry[1]
    cache.pop(cache_key, None)
    return None


def _store_cached_result(cache_key: tuple, result: DiscoveryResult) -> None:
    now = time.monotonic()
    cache: dict = st.session_state.setdefault("discovery_cache", {})
    for k in [k for k, (ts, _) in cache.items() if now - ts >= RESULT_CACHE_TTL_SECONDS]:
        cache.pop(k, None)
    if len(cache) >= 12:
        cache.pop(next(iter(cache)), None)
    cache[cache_key] = (now, result)


def _inject_styles() -> None:
    _render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
        :root {
            --navy-deep: #0B1F3A; --navy-mid: #174463; --cream: #F7F4EE;
            --surface: #FFFFFF; --input-bg: #FAF8F4; --border: #E6E0D4;
            --border-strong: #DDD6C8; --ink: #1E293B; --muted: #64748B;
            --teal: #0F766E; --teal-soft: #E7F5F3;
            --terracotta: #D4622A; --terracotta-dark: #B84E1B; --terracotta-soft: #FDF0E8;
        }
        .stApp, [data-testid="stAppViewContainer"] {
            overflow-x: hidden;
            background:
                radial-gradient(circle at 8% 4%, rgba(15, 118, 110, 0.06), transparent 34%),
                radial-gradient(circle at 92% 10%, rgba(212, 98, 42, 0.06), transparent 32%),
                var(--cream);
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--ink);
        }
        #MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
        [data-testid="stHeader"] { background: transparent; }
        .block-container { max-width: 1120px; padding: 1.5rem 1.5rem 3.25rem; box-sizing: border-box; }
        /* Hero */
        .hero-banner {
            position: relative; overflow: hidden; box-sizing: border-box; max-width: 100%;
            background: linear-gradient(132deg, #091B33 0%, #102F50 56%, #164463 100%);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 20px; padding: clamp(1.5rem, 3vw, 2.25rem) clamp(1.4rem, 3.4vw, 2.5rem);
            margin-bottom: 1.2rem; color: #FFFFFF; box-shadow: 0 18px 42px rgba(11, 31, 58, 0.16);
        }
        .hero-banner::before, .hero-banner::after { content: ""; position: absolute; border-radius: 50%; pointer-events: none; }
        .hero-banner::before { top: -90px; right: -70px; width: 280px; height: 280px; background: radial-gradient(circle, rgba(94, 234, 212, 0.18), transparent 68%); }
        .hero-banner::after { bottom: -110px; left: 32%; width: 260px; height: 260px; background: radial-gradient(circle, rgba(240, 138, 75, 0.14), transparent 70%); }
        .hero-route-art {
            position: absolute; right: 10px; bottom: -14px; width: 340px; height: 210px;
            pointer-events: none; z-index: 0; opacity: 0.95;
        }
        .hero-top, .hero-title, .hero-subtitle, .hero-chips { position: relative; z-index: 1; }
        .hero-top { display: flex; align-items: center; justify-content: space-between; gap: 1rem; margin-bottom: 0.85rem; }
        .hero-eyebrow {
            display: inline-flex; align-items: center; gap: 0.45rem; font-size: 0.72rem; font-weight: 700;
            letter-spacing: 0.09em; text-transform: uppercase; color: #7CF0DC;
            background: rgba(94, 234, 212, 0.11); border: 1px solid rgba(94, 234, 212, 0.28);
            padding: 0.3rem 0.8rem; border-radius: 999px;
        }
        .eyebrow-dot { width: 6px; height: 6px; border-radius: 50%; background: #5EEAD4; box-shadow: 0 0 0 3px rgba(94, 234, 212, 0.2); }
        .hero-emblem {
            width: 44px; height: 44px; flex-shrink: 0; display: flex; align-items: center; justify-content: center;
            border-radius: 13px; background: rgba(255, 255, 255, 0.09); border: 1px solid rgba(255, 255, 255, 0.18);
        }
        .hero-title {
            font-family: 'Fraunces', Georgia, serif; font-size: clamp(1.72rem, 3.6vw, 2.55rem);
            font-weight: 700; line-height: 1.1; letter-spacing: -0.025em; color: #FFFFFF; margin: 0 0 0.52rem;
        }
        .hero-subtitle {
            font-size: clamp(0.95rem, 1.65vw, 1.04rem); line-height: 1.56;
            color: rgba(255, 255, 255, 0.86); max-width: 590px; margin: 0 0 1.15rem;
        }
        .hero-chips { display: flex; flex-wrap: wrap; gap: 0.55rem; }
        .hero-chip {
            display: inline-flex; align-items: center; gap: 0.42rem;
            font-size: 0.78rem; font-weight: 500; color: rgba(255, 255, 255, 0.92);
            background: rgba(255, 255, 255, 0.09); border: 1px solid rgba(255, 255, 255, 0.16);
            padding: 0.3rem 0.78rem; border-radius: 999px;
        }
        .chip-dot-teal { width: 6px; height: 6px; border-radius: 50%; background: #5EEAD4; }
        .chip-dot-coral { width: 6px; height: 6px; border-radius: 50%; background: #F08A4B; }
        .chip-dot-light { width: 6px; height: 6px; border-radius: 50%; background: rgba(255, 255, 255, 0.72); }
        /* Cards */
        :is(.st-key-discovery_card, .st-key-places_result_card, .st-key-food_result_card) {
            background: var(--surface); border: 1px solid #E4DDD0; border-radius: 18px;
            box-shadow: 0 10px 32px rgba(11, 31, 58, 0.055); box-sizing: border-box; max-width: 100%;
        }
        .st-key-discovery_card { padding: 1.55rem 1.8rem 1.65rem; }
        :is(.st-key-places_result_card, .st-key-food_result_card) { padding: 1.45rem 1.55rem; }
        .st-key-places_result_card { border-top: 3.5px solid var(--teal); }
        .st-key-food_result_card { border-top: 3.5px solid var(--terracotta); }
        /* Form typography */
        .field-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.5rem; margin-bottom: 0.42rem; }
        .field-label-wrap { display: inline-flex; align-items: center; gap: 0.5rem; }
        .step-num {
            width: 21px; height: 21px; border-radius: 999px;
            display: inline-flex; align-items: center; justify-content: center;
            background: #EDF1F6; color: var(--navy-deep); font-size: 0.72rem; font-weight: 700; flex-shrink: 0;
        }
        .field-label { font-size: 0.8rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--navy-deep); }
        .field-hint { font-size: 0.8rem; color: var(--muted); }
        .card-divider { height: 1px; background: #ECE7DC; margin: 0.8rem 0 0.7rem; }
        .section-heading { font-family: 'Fraunces', Georgia, serif; font-size: 1.32rem; font-weight: 600; color: var(--navy-deep); margin: 0 0 0.18rem; }
        .section-sub { font-size: 0.9rem; color: var(--muted); margin: 0 0 0.5rem; }
        .pref-header {
            display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.5rem;
            margin: 0.55rem 0 0.35rem; padding: 0.45rem 0.72rem; border-radius: 10px; background: var(--input-bg);
            border: 1px solid #ECE7DC;
        }
        .pref-title-wrap, .card-title-wrap { display: inline-flex; align-items: center; gap: 0.5rem; }
        .pref-dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
        .dot-places { background: var(--teal); }
        .dot-food { background: var(--terracotta); }
        .pref-title { font-size: 0.92rem; font-weight: 700; color: var(--navy-deep); }
        .pref-badge { font-size: 0.72rem; font-weight: 600; padding: 0.2rem 0.62rem; border-radius: 999px; white-space: nowrap; }
        .badge-places, .chip-places { background: var(--teal-soft); color: var(--teal); }
        .badge-food, .chip-food { background: var(--terracotta-soft); color: var(--terracotta-dark); }
        .badge-both { background: #E6ECF3; color: var(--navy-deep); }
        .badge-inactive { background: #E6EAEF; color: var(--muted); }
        .dot-inactive { background: #94A3B8; }
        /* Side-by-side agent selector cards */
        :is(.st-key-places_agent_active, .st-key-food_agent_active, .st-key-places_agent_inactive, .st-key-food_agent_inactive) {
            border-radius: 16px; padding: 1.05rem 1.15rem 1.1rem; box-sizing: border-box; height: 100%;
            transition: border-color 0.2s ease, background 0.2s ease, opacity 0.2s ease, box-shadow 0.2s ease;
        }
        .st-key-places_agent_active {
            background: #FBFDFC;
            border: 1.5px solid rgba(15, 118, 110, 0.34); border-top: 3.5px solid var(--teal);
            box-shadow: 0 6px 20px rgba(15, 118, 110, 0.08);
        }
        .st-key-food_agent_active {
            background: #FFFCFA;
            border: 1.5px solid rgba(212, 98, 42, 0.34); border-top: 3.5px solid var(--terracotta);
            box-shadow: 0 6px 20px rgba(212, 98, 42, 0.08);
        }
        :is(.st-key-places_agent_inactive, .st-key-food_agent_inactive) {
            background: #F4F2ED; border: 1px solid #DFD9CE; border-top: 3.5px solid #CBD5E1;
            opacity: 0.62; box-shadow: none;
        }
        .agent-card-head {
            display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
            gap: 0.45rem; padding-bottom: 0.55rem; margin-bottom: 0.25rem; border-bottom: 1px solid rgba(11, 31, 58, 0.07);
        }
        .agent-card-sub { font-size: 0.78rem; color: var(--muted); margin: 0 0 0.35rem; }
        /* Destination & optional custom preference inputs */
        :is(.st-key-destination_input, .st-key-places_other, .st-key-food_other) [data-baseweb="input"] {
            background: var(--input-bg) !important; border: 1.5px solid var(--border-strong) !important;
            border-radius: 12px !important; min-height: 48px !important; box-shadow: none !important;
            transition: border-color 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
        }
        :is(.st-key-destination_input, .st-key-places_other, .st-key-food_other) [data-baseweb="input"]:hover {
            border-color: #C7BEB0 !important;
        }
        :is(.st-key-destination_input, .st-key-places_other, .st-key-food_other) [data-baseweb="input"]:focus-within {
            background: #FFFFFF !important; border-color: var(--teal) !important;
            box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.14) !important;
        }
        :is(.st-key-destination_input, .st-key-places_other, .st-key-food_other) :is([data-baseweb="base-input"], input) {
            background: transparent !important; border: none !important; box-shadow: none !important;
            color: var(--navy-deep) !important; font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 0.96rem !important; padding: 0.62rem 0.95rem !important;
        }
        /* Agent selector */
        .st-key-agent_selector [data-testid="stButtonGroup"] > div { display: flex !important; flex-wrap: wrap !important; gap: 0.5rem !important; }
        .st-key-agent_selector button {
            border-radius: 12px !important; border: 1.5px solid var(--border-strong) !important;
            background: var(--input-bg) !important; color: var(--navy-deep) !important;
            font-weight: 600 !important; min-height: 44px !important; padding: 0.42rem 1.05rem !important;
            transition: all 0.16s ease !important;
        }
        .st-key-agent_selector button:hover { border-color: #9FB0C4 !important; background: #F1F5F9 !important; }
        .st-key-agent_selector button:is([data-testid="stBaseButton-segmented_controlActive"], [kind="segmented_controlActive"], [aria-pressed="true"]) {
            background: var(--navy-deep) !important; border-color: var(--navy-deep) !important; color: #FFFFFF !important;
            box-shadow: 0 4px 12px rgba(11, 31, 58, 0.18) !important;
        }
        .st-key-agent_selector button:is([data-testid="stBaseButton-segmented_controlActive"], [kind="segmented_controlActive"], [aria-pressed="true"]) :is(p, span) { color: #FFFFFF !important; }
        .pref-cat-label {
            font-size: 0.74rem; font-weight: 700; letter-spacing: 0.05em;
            text-transform: uppercase; color: var(--muted); margin: 0.55rem 0 0.25rem;
        }
        /* Preference chips */
        :is(.st-key-places_prefs, .st-key-food_prefs) :is([data-testid="stPills"] > div, [data-testid="stButtonGroup"] > div, [data-testid="stButtonGroup"]) {
            display: flex !important; flex-wrap: wrap !important; overflow: visible !important;
            max-width: 100% !important; gap: 0.5rem !important;
        }
        :is(.st-key-places_prefs, .st-key-food_prefs) button {
            border-radius: 999px !important; border: 1px solid var(--border-strong) !important;
            background: var(--input-bg) !important; color: var(--navy-deep) !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important; font-size: 0.87rem !important;
            font-weight: 500 !important; min-height: 38px !important; padding: 0.35rem 0.92rem !important;
            white-space: nowrap !important; transition: all 0.16s ease !important;
        }
        .st-key-places_prefs button:hover { border-color: var(--teal) !important; background: var(--teal-soft) !important; }
        .st-key-food_prefs button:hover { border-color: var(--terracotta) !important; background: var(--terracotta-soft) !important; }
        .st-key-places_prefs button:is([data-testid="stBaseButton-pillsActive"], [kind="pillsActive"], [aria-pressed="true"]) {
            background: var(--teal) !important; border-color: var(--teal) !important;
            color: #FFFFFF !important; box-shadow: 0 4px 12px rgba(15, 118, 110, 0.24) !important;
        }
        .st-key-food_prefs button:is([data-testid="stBaseButton-pillsActive"], [kind="pillsActive"], [aria-pressed="true"]) {
            background: var(--terracotta) !important; border-color: var(--terracotta) !important;
            color: #FFFFFF !important; box-shadow: 0 4px 12px rgba(212, 98, 42, 0.24) !important;
        }
        :is(.st-key-places_prefs, .st-key-food_prefs) button:is([data-testid="stBaseButton-pillsActive"], [kind="pillsActive"], [aria-pressed="true"]) :is(p, span) {
            color: #FFFFFF !important;
        }
        /* Discover CTA */
        .cta-spacer { height: 0.55rem; }
        :is(.st-key-discover_btn button, [data-testid="stFormSubmitButton"] button, button[data-testid="stBaseButton-primaryFormSubmit"], button[data-testid="stBaseButton-primary"], button[kind="primary"]) {
            background: linear-gradient(135deg, #DB682B 0%, var(--terracotta-dark) 100%) !important;
            border: 1px solid rgba(255, 255, 255, 0.14) !important; border-radius: 12px !important; min-height: 52px !important;
            color: #FFFFFF !important; font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 0.98rem !important; font-weight: 700 !important; letter-spacing: 0.015em;
            box-shadow: 0 10px 24px rgba(212, 98, 42, 0.25) !important;
            transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease !important;
        }
        :is(.st-key-discover_btn button, [data-testid="stFormSubmitButton"] button, button[data-testid="stBaseButton-primaryFormSubmit"], button[data-testid="stBaseButton-primary"], button[kind="primary"]) :is(p, span) {
            color: #FFFFFF !important; font-weight: 700 !important;
        }
        :is(.st-key-discover_btn button, [data-testid="stFormSubmitButton"] button, button[data-testid="stBaseButton-primaryFormSubmit"], button[data-testid="stBaseButton-primary"], button[kind="primary"]):hover {
            transform: translateY(-1px); box-shadow: 0 14px 26px rgba(212, 98, 42, 0.34) !important; filter: brightness(1.03);
        }
        /* Results */
        .results-header {
            display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
            gap: 0.75rem; margin: 1.9rem 0 0.9rem; padding-bottom: 0.7rem; border-bottom: 2px solid var(--border);
        }
        .results-title { font-family: 'Fraunces', Georgia, serif; font-size: clamp(1.38rem, 2.8vw, 1.65rem); font-weight: 700; color: var(--navy-deep); margin: 0; }
        .results-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 0.42rem; }
        .meta-chip { font-size: 0.75rem; font-weight: 600; padding: 0.22rem 0.66rem; border-radius: 999px; }
        .card-header {
            display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
            gap: 0.65rem; padding-bottom: 0.85rem; margin-bottom: 1rem; border-bottom: 1px solid var(--border);
        }
        .card-header-badges { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 0.42rem; }
        .card-count {
            font-size: 0.72rem; font-weight: 600; color: var(--muted);
            background: var(--input-bg); border: 1px solid var(--border);
            padding: 0.18rem 0.56rem; border-radius: 999px; white-space: nowrap;
        }
        .card-title { font-family: 'Fraunces', Georgia, serif; font-size: 1.24rem; font-weight: 600; color: var(--navy-deep); margin: 0; }
        /* Recommendation cards */
        .rec-list { display: flex; flex-direction: column; gap: 0.88rem; }
        .rec-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 0.95rem; }
        .rec-card {
            display: flex; flex-direction: column; justify-content: space-between; gap: 0.8rem;
            background: var(--surface); border: 1px solid #EAE4D9; border-radius: 14px;
            padding: 1.08rem 1.2rem; box-shadow: 0 2px 10px rgba(11, 31, 58, 0.04);
            transition: border-color 0.18s ease, box-shadow 0.18s ease, transform 0.18s ease;
            box-sizing: border-box;
        }
        .rec-card:hover { transform: translateY(-1px); box-shadow: 0 8px 20px rgba(11, 31, 58, 0.07); }
        .rec-card-places:hover { border-color: rgba(15, 118, 110, 0.36); }
        .rec-card-food:hover { border-color: rgba(212, 98, 42, 0.36); }
        .rec-card-body { display: flex; flex-direction: column; gap: 0.45rem; background: transparent; }
        .rec-card-head { display: flex; align-items: flex-start; gap: 0.62rem; background: transparent; }
        .rec-num {
            flex-shrink: 0; min-width: 1.65rem; height: 1.65rem; padding: 0 0.38rem;
            display: inline-flex; align-items: center; justify-content: center;
            border-radius: 8px; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.02em;
            margin-top: 0.04rem; box-sizing: border-box;
        }
        .rec-num-places { background: var(--teal-soft); color: var(--teal); }
        .rec-num-food { background: var(--terracotta-soft); color: var(--terracotta-dark); }
        .rec-title {
            font-family: 'Fraunces', Georgia, serif; font-size: 1.05rem; font-weight: 600;
            line-height: 1.32; color: var(--navy-deep); margin: 0; background: transparent;
        }
        .rec-desc {
            font-size: 0.915rem; line-height: 1.62; color: #334155;
            margin: 0; background: transparent; overflow-wrap: anywhere;
        }
        .rec-card-foot { padding-top: 0.15rem; background: transparent; }
        .rec-map-btn {
            display: inline-flex; align-items: center; gap: 0.42rem;
            font-family: 'Plus Jakarta Sans', sans-serif; font-size: 0.82rem; font-weight: 600;
            line-height: 1; text-decoration: none !important; padding: 0.5rem 0.88rem;
            border-radius: 10px; border: 1px solid transparent;
            transition: background 0.16s ease, color 0.16s ease, border-color 0.16s ease;
            box-sizing: border-box;
        }
        .rec-map-btn:focus-visible { outline: 2px solid var(--navy-deep); outline-offset: 2px; }
        .rec-map-places { background: #F0FAF8; border-color: rgba(15, 118, 110, 0.22); color: var(--teal) !important; }
        .rec-map-places:hover { background: var(--teal); border-color: var(--teal); color: #FFFFFF !important; }
        .rec-map-food { background: #FEF4EE; border-color: rgba(212, 98, 42, 0.24); color: var(--terracotta-dark) !important; }
        .rec-map-food:hover { background: var(--terracotta); border-color: var(--terracotta); color: #FFFFFF !important; }
        /* Prevent unintended blue selection-style highlights */
        :is(.st-key-places_result_card, .st-key-food_result_card) ::selection,
        .rec-card ::selection { background: rgba(15, 118, 110, 0.14); color: var(--navy-deep); }
        :is(.st-key-places_result_card, .st-key-food_result_card) [data-testid="stMarkdownContainer"] {
            color: var(--ink); line-height: 1.65; font-size: 0.94rem; overflow-wrap: anywhere;
        }
        :is(.st-key-places_result_card, .st-key-food_result_card) [data-testid="stMarkdownContainer"] ul { padding-left: 1.2rem; margin-bottom: 0.5rem; }
        :is(.st-key-places_result_card, .st-key-food_result_card) [data-testid="stMarkdownContainer"] li { margin-bottom: 0.38rem; }
        :is(.st-key-places_result_card, .st-key-food_result_card) [data-testid="stMarkdownContainer"] a:not(.rec-map-btn) {
            color: var(--teal) !important; font-weight: 600; text-decoration: none;
            border-bottom: 1px solid rgba(15, 118, 110, 0.32); overflow-wrap: anywhere; word-break: break-word;
        }
        :is(.st-key-places_result_card, .st-key-food_result_card) [data-testid="stMarkdownContainer"] a:not(.rec-map-btn):hover { border-bottom-color: var(--teal); }
        /* Alerts, empty states & footer */
        [data-testid="stAlert"] { border-radius: 12px !important; border: 1px solid var(--border) !important; }
        [data-testid="stSpinner"] { padding: 0.5rem 0; }
        .empty-state-panel {
            margin-top: 1.35rem; padding: 1.25rem 1.45rem; border-radius: 16px;
            background: rgba(255, 255, 255, 0.72); border: 1px dashed #D7CFC0;
            display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.9rem;
        }
        .empty-state-title { font-family: 'Fraunces', Georgia, serif; font-size: 1.05rem; font-weight: 600; color: var(--navy-deep); margin: 0 0 0.18rem; }
        .empty-state-sub { font-size: 0.85rem; color: var(--muted); margin: 0; }
        .empty-examples { display: flex; flex-wrap: wrap; gap: 0.45rem; }
        .example-pill {
            font-size: 0.76rem; font-weight: 600; color: var(--navy-mid);
            background: var(--surface); border: 1px solid var(--border);
            padding: 0.28rem 0.7rem; border-radius: 999px; white-space: nowrap;
        }
        .section-empty {
            padding: 1.15rem 1.2rem; border-radius: 12px; background: var(--input-bg);
            border: 1px dashed var(--border-strong); color: var(--muted); font-size: 0.9rem;
            text-align: center;
        }
        .results-status { font-size: 0.76rem; font-weight: 600; color: var(--muted); white-space: nowrap; }
        /* Live loading state */
        @keyframes spin-smooth { to { transform: rotate(360deg); } }
        @keyframes pulse-soft { 0%, 100% { opacity: 0.55; } 50% { opacity: 1; } }
        .live-status-bar {
            display: flex; align-items: center; gap: 0.75rem;
            padding: 0.9rem 1.15rem; margin-bottom: 1rem; border-radius: 14px;
            background: var(--surface); border: 1px solid #DFD8CA;
            box-shadow: 0 4px 16px rgba(11, 31, 58, 0.045);
        }
        .live-spinner {
            width: 18px; height: 18px; flex-shrink: 0; border-radius: 50%;
            border: 2.5px solid #D9E6E4; border-top-color: var(--teal);
            animation: spin-smooth 0.8s linear infinite;
        }
        .live-spinner-food { border-color: #F3DFD3; border-top-color: var(--terracotta); }
        .live-status-text { font-size: 0.9rem; font-weight: 600; color: var(--navy-deep); margin: 0; }
        .live-status-sub { font-size: 0.8rem; color: var(--muted); margin: 0.08rem 0 0; }
        .loading-card {
            display: flex; flex-direction: column; gap: 0.55rem; padding: 1.1rem 1.2rem;
            border-radius: 14px; background: var(--input-bg); border: 1px solid #EAE4D9;
            animation: pulse-soft 1.4s ease-in-out infinite;
        }
        .loading-line { height: 11px; border-radius: 999px; background: #E3DDD1; }
        .loading-line-title { height: 14px; width: 52%; background: #D7D0C2; }
        .loading-line-short { width: 72%; }
        .subtle-footer { text-align: center; font-size: 0.78rem; color: var(--muted); margin-top: 1.8rem; }
        @media (max-width: 768px) {
            .block-container { padding: 1rem 0.9rem 2.4rem; }
            .hero-banner { border-radius: 16px; }
            .hero-route-art { display: none; }
            .hero-emblem { width: 40px; height: 40px; border-radius: 11px; }
            .st-key-discovery_card { padding: 1.15rem 1.05rem; }
            :is(.st-key-places_result_card, .st-key-food_result_card) { padding: 1.1rem 1rem; }
            .rec-grid { grid-template-columns: 1fr; }
            .rec-card { padding: 0.95rem 1rem; border-radius: 12px; }
            .empty-state-panel { padding: 1rem 1.05rem; }
        }
        </style>
        """
    )


def _render_hero() -> None:
    _render_html(
        f"""
        <section class="hero-banner">
            {HERO_ROUTE_SVG}
            <div class="hero-top">
                <span class="hero-eyebrow"><span class="eyebrow-dot"></span>Multi-Agent Travel Discovery</span>
                <div class="hero-emblem">{COMPASS_SVG}</div>
            </div>
            <h1 class="hero-title">AI Travel Discovery Assistant</h1>
            <p class="hero-subtitle">Specialized AI agents search live web results to uncover top attractions and local dining&mdash;complete with verified Google Maps links.</p>
            <div class="hero-chips">
                <span class="hero-chip"><span class="chip-dot-teal"></span>Places Agent</span>
                <span class="hero-chip"><span class="chip-dot-coral"></span>Food Agent</span>
                <span class="hero-chip"><span class="chip-dot-light"></span>Google Maps Links</span>
            </div>
        </section>
        """
    )


def _render_empty_state() -> None:
    _render_html(
        """
        <div class="empty-state-panel">
            <div>
                <p class="empty-state-title">Ready to explore a destination?</p>
                <p class="empty-state-sub">Enter any city, pick optional preferences, and let the agents curate verified spots.</p>
            </div>
            <div class="empty-examples">
                <span class="example-pill">Paris &middot; Museums &amp; Desserts</span>
                <span class="example-pill">Rome &middot; History &amp; Local Food</span>
                <span class="example-pill">Tokyo &middot; Hidden Gems &amp; Caf&eacute;s</span>
            </div>
        </div>
        """
    )


def _select_agent() -> str:
    options = list(AGENT_OPTIONS)
    if hasattr(st, "segmented_control"):
        params = inspect.signature(st.segmented_control).parameters
        kwargs: dict = {"options": options, "default": options[0], "key": "agent_selector", "label_visibility": "collapsed"}
        if "width" in params:
            kwargs["width"] = "stretch"
        selected = st.segmented_control("Choose an agent", **kwargs)
        return selected or options[0]
    return st.radio("Choose an agent", options, index=0, horizontal=True, key="agent_selector", label_visibility="collapsed")


def _select_preferences(label: str, options: list[str], key: str, *, disabled: bool = False) -> list[str]:
    if hasattr(st, "pills"):
        params = inspect.signature(st.pills).parameters
        kwargs: dict = {"options": options, "selection_mode": "multi", "key": key, "label_visibility": "collapsed"}
        if "wrap" in params:
            kwargs["wrap"] = True
        if "width" in params:
            kwargs["width"] = "stretch"
        if "disabled" in params:
            kwargs["disabled"] = disabled
        selected = st.pills(label, **kwargs)
        return list(selected) if selected else []

    cols = st.columns(2)
    return [opt for idx, opt in enumerate(options) if cols[idx % 2].checkbox(opt, key=f"{key}_{idx}", disabled=disabled)]


def _select_categorized_preferences(
    categories: dict[str, list[str]],
    key_prefix: str,
    other_placeholder: str,
    *,
    disabled: bool = False,
) -> list[str]:
    selected: list[str] = []
    container = st.container(key=f"{key_prefix}_prefs") if "key" in inspect.signature(st.container).parameters else st.container()
    with container:
        for idx, (category_name, options) in enumerate(categories.items()):
            _render_html(f'<div class="pref-cat-label">{html.escape(category_name)}</div>')
            selected.extend(_select_preferences(category_name, options, f"{key_prefix}_cat_{idx}", disabled=disabled))
        _render_html('<div class="pref-cat-label">Other (optional)</div>')
        other_text = st.text_input(
            "Other",
            placeholder=other_placeholder,
            key=f"{key_prefix}_other",
            label_visibility="collapsed",
            disabled=disabled,
        )
    custom_items = [item.strip() for item in other_text.split(",") if item.strip()]
    return list(dict.fromkeys([*selected, *custom_items]))


def _render_agent_card(
    kind: str,
    title: str,
    active_sub: str,
    categories: dict[str, list[str]],
    other_placeholder: str,
    is_active: bool,
) -> list[str]:
    state_suffix = "active" if is_active else "inactive"
    dot_cls = f"dot-{kind}" if is_active else "dot-inactive"
    badge_cls = f"badge-{kind}" if is_active else "badge-inactive"
    badge_text = "Active" if is_active else "Inactive"
    sub_text = active_sub if is_active else "Inactive — will not run"
    with _card_container(f"{kind}_agent_{state_suffix}"):
        _render_html(
            f'<div class="agent-card-head">'
            f'<span class="pref-title-wrap"><span class="pref-dot {dot_cls}"></span>'
            f'<span class="pref-title">{html.escape(title)}</span></span>'
            f'<span class="pref-badge {badge_cls}">{badge_text}</span>'
            f'</div><p class="agent-card-sub">{html.escape(sub_text)}</p>'
        )
        return _select_categorized_preferences(categories, kind, other_placeholder, disabled=not is_active)


def _discover_button(label: str, key: str, disabled: bool = False) -> bool:
    params = inspect.signature(st.form_submit_button).parameters
    kwargs: dict = {"type": "primary", "disabled": disabled}
    if "key" in params:
        kwargs["key"] = key
    kwargs["width" if "width" in params else "use_container_width"] = "stretch" if "width" in params else True
    return st.form_submit_button(label, **kwargs)


def _parse_recommendations(text: str) -> list[dict[str, str]]:
    """Parse **Title**, description, and optional Google Maps URL blocks without changing order."""
    matches = list(_BOLD_TITLE_RE.finditer(text))
    if not matches:
        return []
    items: list[dict[str, str]] = []
    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        title = match.group(1).strip(" :—-")
        body = text[match.end():end].strip()
        map_url = ""
        if link_match := _MAP_LINK_RE.search(body):
            map_url = (link_match.group(1) or link_match.group(2) or "").rstrip(".,;:")
        desc_lines = [
            ln.strip().lstrip("-* ").strip()
            for ln in body.splitlines()
            if ln.strip() and not ln.lstrip(" -*\t").lower().startswith("map:")
        ]
        items.append({"title": title, "description": " ".join(desc_lines), "map_url": map_url})
    return items


def _request_header_html(req: DiscoveryInput, title_prefix: str, status_text: str = "") -> str:
    tags_html = [f'<span class="pref-badge badge-{req.request_type}">{html.escape(REQUEST_TYPE_LABELS[req.request_type])}</span>']
    for raw_text, chip_cls in ((req.interests, "chip-places"), (req.food_preference, "chip-food")):
        for item in (x.strip() for x in raw_text.split(",") if x.strip()):
            tags_html.append(f'<span class="meta-chip {chip_cls}">{html.escape(item)}</span>')
    if status_text:
        tags_html.append(f'<span class="results-status">&middot; {html.escape(status_text)}</span>')
    return (
        f'<div class="results-header">'
        f'<h2 class="results-title">{html.escape(title_prefix)} {html.escape(req.destination)}</h2>'
        f'<div class="results-meta">{"".join(tags_html)}</div>'
        f'</div>'
    )


def _render_loading_cards(section_key: str, label: str) -> None:
    _, title, badge, dot_class, badge_class, _ = CARD_CONFIG[section_key]
    spinner_cls = "live-spinner live-spinner-food" if section_key == "food" else "live-spinner"
    skeletons = (
        '<div class="loading-card"><div class="loading-line loading-line-title"></div>'
        '<div class="loading-line"></div><div class="loading-line loading-line-short"></div></div>'
    ) * 2
    _render_html(
        f"""
        <div class="st-key-{section_key}_result_card" style="padding:1.35rem 1.45rem;">
            <div class="card-header">
                <div class="card-title-wrap">
                    <span class="pref-dot {dot_class}"></span>
                    <h3 class="card-title">{html.escape(title)}</h3>
                </div>
                <span class="pref-badge {badge_class}">{html.escape(badge)}</span>
            </div>
            <div class="live-status-bar">
                <span class="{spinner_cls}"></span>
                <div><p class="live-status-text">{html.escape(label)}</p></div>
            </div>
            <div class="rec-list">{skeletons}</div>
        </div>
        """
    )


def _build_section_html(section_key: str, content: str | None, *, wide: bool = False) -> tuple[str, str]:
    """Build card header and body HTML; returns ('html', markup) or ('markdown', text)."""
    key, title, badge, dot_class, badge_class, empty_message = CARD_CONFIG[section_key]
    cleaned = clean_recommendation_lines(content)
    items = _parse_recommendations(cleaned) if cleaned else []
    count_label = f"{len(items)} {'pick' if len(items) == 1 else 'picks'}" if items else ""
    count_html = f'<span class="card-count">{html.escape(count_label)}</span>' if count_label else ""
    header_html = (
        f'<div class="card-header">'
        f'<div class="card-title-wrap"><span class="pref-dot {dot_class}"></span>'
        f'<h3 class="card-title">{html.escape(title)}</h3></div>'
        f'<div class="card-header-badges">{count_html}'
        f'<span class="pref-badge {badge_class}">{html.escape(badge)}</span></div>'
        f'</div>'
    )
    if items:
        layout_cls = "rec-grid" if wide else "rec-list"
        cards_html: list[str] = []
        for idx, item in enumerate(items, start=1):
            safe_title = html.escape(item["title"])
            safe_desc = re.sub(r"\*([^*\n]+)\*", r"<em>\1</em>", html.escape(item["description"]))
            desc_html = f'<p class="rec-desc">{safe_desc}</p>' if safe_desc else ""
            foot_html = ""
            if item["map_url"]:
                safe_url = html.escape(item["map_url"], quote=True)
                foot_html = (
                    f'<div class="rec-card-foot">'
                    f'<a class="rec-map-btn rec-map-{section_key}" href="{safe_url}" '
                    f'target="_blank" rel="noopener noreferrer">{MAP_PIN_SVG}<span>View on Google Maps</span></a>'
                    f'</div>'
                )
            cards_html.append(
                f'<article class="rec-card rec-card-{section_key}">'
                f'<div class="rec-card-body"><div class="rec-card-head">'
                f'<span class="rec-num rec-num-{section_key}">{idx:02d}</span>'
                f'<h4 class="rec-title">{safe_title}</h4></div>{desc_html}</div>'
                f'{foot_html}</article>'
            )
        return ("html", f'{header_html}<div class="{layout_cls}">{"".join(cards_html)}</div>')
    if cleaned:
        return ("markdown", header_html + "\n\n" + cleaned)
    return ("html", f'{header_html}<div class="section-empty">{html.escape(empty_message)}</div>')


def _render_section_content(section_key: str, content: str | None, *, wide: bool = False, live: bool = False) -> None:
    key = CARD_CONFIG[section_key][0]
    mode, payload = _build_section_html(section_key, content, wide=wide)
    if live and mode == "html":
        _render_html(f'<div class="st-key-{key}">{payload}</div>')
        return
    with _card_container(key) if not live else st.container():
        if mode == "html":
            _render_html(payload)
        else:
            header_html, _, body_md = payload.partition("\n\n")
            _render_html(header_html)
            st.markdown(body_md)


def _render_results(result: DiscoveryResult) -> None:
    req = result.request
    from_cache = bool(st.session_state.get("discovery_from_cache", False))
    elapsed = result.metrics.get("total_seconds") if result.metrics else None
    status_text = "Cached" if from_cache else (f"{float(elapsed):.1f}s" if elapsed is not None else "")
    _render_html(_request_header_html(req, "Discoveries in", status_text))

    if req.request_type == "both":
        col_places, col_food = st.columns(2, gap="medium")
        with col_places:
            _render_section_content("places", result.response.places_recommendations)
        with col_food:
            _render_section_content("food", result.response.food_recommendations)
    else:
        content = result.response.places_recommendations if req.request_type == "places" else result.response.food_recommendations
        _render_section_content(req.request_type, content, wide=True)

    if from_cache:
        _render_html('<div class="subtle-footer">Loaded from recent session cache &middot; Powered by Discovery Supervisor, Places Agent &amp; Food Agent</div>')
    elif elapsed is not None:
        _render_html(f'<div class="subtle-footer">Completed in {float(elapsed):.1f}s &middot; Powered by Discovery Supervisor, Places Agent &amp; Food Agent</div>')


def _render_live_state(
    slot,
    req: DiscoveryInput,
    stage_text: str,
    completed: set[str],
    partials: dict[str, str | None],
) -> None:
    with slot.container():
        _render_html(_request_header_html(req, "Discovering", "In progress"))
        _render_html(
            f'<div class="live-status-bar"><span class="live-spinner"></span>'
            f'<div><p class="live-status-text">{html.escape(stage_text)}</p>'
            f'<p class="live-status-sub">Searching live web results and verifying Google Maps links.</p></div></div>'
        )
        if req.request_type == "both":
            col_places, col_food = st.columns(2, gap="medium")
            with col_places:
                if "places_agent" in completed:
                    _render_section_content("places", partials.get("places"), live=True)
                else:
                    _render_loading_cards("places", "Finding attractions...")
            with col_food:
                if "food_agent" in completed:
                    _render_section_content("food", partials.get("food"), live=True)
                else:
                    waiting = "Finding food & dining..." if "places_agent" in completed else "Waiting for Places Agent..."
                    _render_loading_cards("food", waiting)
        else:
            agent_key = req.request_type
            agent_name = f"{agent_key}_agent"
            if agent_name in completed:
                _render_section_content(agent_key, partials.get(agent_key), wide=True, live=True)
            else:
                _render_loading_cards(agent_key, f"Finding {REQUEST_TYPE_LABELS[agent_key].lower()}...")


def main() -> None:
    st.set_page_config(
        page_title="AI Travel Discovery Assistant",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_styles()
    _render_hero()

    last_ts = st.session_state.get("last_submit_ts")
    pending_request: DiscoveryInput | None = st.session_state.get("pending_request")
    is_busy = bool(st.session_state.get("is_submitting")) or pending_request is not None
    remaining = max(0.0, SUBMIT_COOLDOWN_SECONDS - (time.monotonic() - last_ts)) if last_ts is not None else 0.0

    with _card_container("discovery_card"):
        _render_html(
            '<div class="field-row"><span class="field-label-wrap"><span class="step-num">1</span><span class="field-label">Choose agents</span></span><span class="field-hint">Select Both Agents, Places Only, or Food Only</span></div>'
        )
        selected_agent = _select_agent()
        request_type = AGENT_OPTIONS[selected_agent]
        places_active = request_type in ("both", "places")
        food_active = request_type in ("both", "food")

        with _discovery_form("discovery_form"):
            _render_html(
                '<div class="card-divider"></div><div class="field-row"><span class="field-label-wrap"><span class="step-num">2</span><span class="field-label">Destination</span></span><span class="field-hint">City, region, or country</span></div>'
            )
            destination = st.text_input("Destination", placeholder="e.g. Rome, Italy", key="destination_input", label_visibility="collapsed")
            _render_html('<div class="card-divider"></div><div class="field-row"><span class="field-label-wrap"><span class="step-num">3</span><span class="field-label">Agents &amp; Preferences</span></span><span class="field-hint">Optional &mdash; only active agents run</span></div>')

            col_places, col_food = st.columns(2, gap="medium")
            with col_places:
                selected_places = _render_agent_card(
                    "places",
                    "Places Agent",
                    "Attractions & sightseeing preferences",
                    PLACES_CATEGORIES,
                    "e.g. rooftop views, vintage bookstores, street art",
                    is_active=places_active,
                )
            with col_food:
                selected_food = _render_agent_card(
                    "food",
                    "Food Agent",
                    "Dining & local flavor preferences",
                    FOOD_CATEGORIES,
                    "e.g. gluten-free, ramen, rooftop brunch",
                    is_active=food_active,
                )

            _render_html('<div class="cta-spacer"></div>')
            btn_label = "Discovering your destinations..." if is_busy else "Discover Recommendations"
            discover_clicked = _discover_button(btn_label, key="discover_btn", disabled=is_busy)

    if discover_clicked and not is_busy:
        cleaned_dest = destination.strip()
        if not cleaned_dest:
            st.warning("Please enter a destination (for example, Rome, Italy).")
        elif remaining > 0:
            st.warning(f"Please wait {math.ceil(remaining)}s before submitting another request.")
        else:
            places_text = ", ".join(selected_places) if request_type in ("places", "both") else ""
            food_text = ", ".join(selected_food) if request_type in ("food", "both") else ""
            cache_key = (cleaned_dest.lower(), places_text.lower(), food_text.lower(), request_type)
            cached_result = _get_cached_result(cache_key)
            st.session_state["last_error"] = None
            if cached_result is not None:
                st.session_state["discovery_result"] = cached_result
                st.session_state["discovery_from_cache"] = True
            else:
                st.session_state["pending_request"] = DiscoveryInput(
                    destination=cleaned_dest,
                    interests=places_text,
                    food_preference=food_text,
                    request_type=request_type,
                )
                st.session_state["pending_cache_key"] = cache_key
                st.session_state["is_submitting"] = True
                st.rerun()

    results_slot = st.empty()
    if pending_request is not None:
        last_signature: tuple | None = None

        def _handle_stream_update(messages: list) -> None:
            nonlocal last_signature
            completed: set[str] = set()
            partials: dict[str, str | None] = {"places": None, "food": None}
            for key, agent_name in (("places", "places_agent"), ("food", "food_agent")):
                for msg in reversed(messages):
                    if isinstance(msg, AIMessage) and msg.name == agent_name and not msg.tool_calls:
                        completed.add(agent_name)
                        raw = str(msg.content).strip()
                        partials[key] = clean_recommendation_lines(raw) if sum(ch.isalnum() for ch in raw) >= 5 else None
                        break

            if pending_request.request_type == "both":
                if "food_agent" in completed:
                    stage = "Finalizing your recommendations..."
                elif "places_agent" in completed:
                    stage = "Places ready — Food Agent is now searching..."
                else:
                    stage = "Discovering your destinations..."
            else:
                stage = "Finalizing your recommendations..." if f"{pending_request.request_type}_agent" in completed else "Discovering your destinations..."

            signature = (stage, tuple(sorted(completed)), partials["places"], partials["food"])
            if signature != last_signature:
                last_signature = signature
                _render_live_state(results_slot, pending_request, stage, completed, partials)

        _render_live_state(results_slot, pending_request, "Discovering your destinations...", set(), {"places": None, "food": None})
        try:
            result = run_discovery_assistant(pending_request, on_update=_handle_stream_update)
            cache_key = st.session_state.get("pending_cache_key")
            if cache_key is not None:
                _store_cached_result(cache_key, result)
            st.session_state["discovery_result"] = result
            st.session_state["discovery_from_cache"] = False
            st.session_state["last_error"] = None
        except Exception as exc:
            st.session_state["last_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            st.session_state["pending_request"] = None
            st.session_state["pending_cache_key"] = None
            st.session_state["is_submitting"] = False
            st.session_state["last_submit_ts"] = time.monotonic()
        st.rerun()

    if last_error := st.session_state.get("last_error"):
        st.error("Unable to complete discovery right now. Please check your configuration and try again.")
        with st.expander("Technical details"):
            st.code(last_error)

    saved_result = st.session_state.get("discovery_result")
    if isinstance(saved_result, DiscoveryResult):
        with results_slot.container():
            _render_results(saved_result)
    elif not last_error:
        with results_slot.container():
            _render_empty_state()


if __name__ == "__main__":
    main()
