"""Two-agent LangGraph Supervisor workflow for the AI Travel Discovery Assistant."""
from collections.abc import Callable
import re
import time
import uuid
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph_supervisor import create_supervisor
from agents.tools import get_tool_metrics, reset_tool_metrics
from agents.workers import create_workers
from core.models import AgentStepTrace, DiscoveryInput, DiscoveryResponse, DiscoveryResult
from infra.config import get_settings
from infra.llm import get_llm

SUPERVISOR_PROMPT = """You are discovery_supervisor for the AI Travel Discovery Assistant, coordinating available specialist workers (`places_agent`, `food_agent`).
Follow `Request Type` strictly:
- `places`: call `transfer_to_places_agent` once, then stop and return a brief final response.
- `food`: call `transfer_to_food_agent` once, then stop and return a brief final response.
- `both`: call `transfer_to_places_agent` first; after it finishes, call `transfer_to_food_agent` once; after both finish, return a brief final response combining both results. Mentioning food in `places_agent`'s response never counts as completing `food`.
Only call transfer tools that are provided to you, and never call the same specialist twice."""

_BLOCKED_PREFIXES = ("ticket price", "entrance fee", "price:", "price :", "source:", "source :", "source url")
_MAPS_RE = re.compile(
    r"\[[^\]]*\]\(\s*<?(https://www\.google\.com/maps/[^\s)<>\"']+)>?\s*\)|<?(https://www\.google\.com/maps/[^\s)<>\]\"']+)>?"
)

def clean_recommendation_lines(text: str | None) -> str | None:
    """Drop ticket-price, entrance-fee, price, and source-citation lines from results."""
    if not text:
        return text
    return "\n".join(
        ln for ln in text.splitlines()
        if not ln.lstrip(" -*\t").replace("**", "").lower().startswith(_BLOCKED_PREFIXES)
    ).strip() or None

def _format_google_maps_links(text: str | None) -> str | None:
    """Normalize Google Maps links idempotently as 'View on Google Maps' Markdown links."""
    if not text:
        return text
    return _MAPS_RE.sub(
        lambda m: f"[View on Google Maps]({m[1]})" if m[1] else f"[View on Google Maps]({(c := m[2].rstrip('.,;:'))}){m[2][len(c):]}",
        text,
    )

def _filter_recommendations(text: str | None) -> str | None:
    """Drop duplicate venue titles and blocks explicitly marked permanently closed."""
    if not text:
        return text
    matches = list(re.finditer(r"^\s*(?:[-*]|\d+\.)?\s*\*\*([^*\n]+)\*\*", text, re.MULTILINE))
    if not matches:
        return text
    seen: set[str] = set()
    kept: list[str] = []
    for i, m in enumerate(matches):
        block = text[m.start():matches[i + 1].start() if i + 1 < len(matches) else len(text)].strip()
        key = " ".join(m.group(1).lower().split())
        low = block.lower()
        if key in seen or ("permanently closed" in low and "not permanently closed" not in low):
            continue
        seen.add(key)
        kept.append(block)
    return "\n\n".join(kept) or None

def build_discovery_graph(llm: BaseChatModel, request_type: str = "both"):
    """Build and compile the LangGraph Supervisor workflow for the selected workers."""
    workers = create_workers(llm)
    if request_type in ("places", "food"):
        workers = [w for w in workers if w.name == f"{request_type}_agent"]
    return create_supervisor(
        workers,
        model=llm,
        prompt=SUPERVISOR_PROMPT,
        supervisor_name="discovery_supervisor",
        output_mode="last_message",
        include_agent_name="inline",
    ).compile()

def run_discovery_assistant(
    request: DiscoveryInput,
    llm: BaseChatModel | None = None,
    on_update: Callable[[list], None] | None = None,
) -> DiscoveryResult:
    """Run discovery_supervisor and return a validated DiscoveryResult."""
    llm = llm or get_llm()
    reset_tool_metrics()
    if hasattr(llm, "reset_metrics"):
        llm.reset_metrics()

    rt = request.request_type
    prompt_lines = [
        "Discover travel recommendations for:",
        f"- Destination: {request.destination}",
        f"- Request Type: {rt}",
        *([f"- Place Interests: {request.interests.strip() or 'Popular and interesting local attractions'}"] if rt in ("both", "places") else []),
        *([f"- Food Preference: {request.food_preference.strip() or 'No specific preference (recommend famous local dishes and popular spots)'}"] if rt in ("both", "food") else []),
        *([f"- Notes: {request.notes.strip()}"] if request.notes.strip() else []),
    ]

    t0 = time.perf_counter()
    graph = build_discovery_graph(llm, request_type=rt)
    payload, cfg = {"messages": [HumanMessage(content="\n".join(prompt_lines))]}, {"recursion_limit": get_settings().max_agent_steps}
    if on_update is None:
        state = graph.invoke(payload, config=cfg)
    else:
        state = {}
        for state in graph.stream(payload, config=cfg, stream_mode="values"):
            on_update(list(state.get("messages", [])))
    total_seconds = round(time.perf_counter() - t0, 2)
    messages = state.get("messages", [])

    outputs = {
        key: _filter_recommendations(clean_recommendation_lines(_format_google_maps_links(next(
            (str(m.content).strip() for m in reversed(messages)
             if isinstance(m, AIMessage) and m.name == f"{key}_agent" and not m.tool_calls and sum(c.isalnum() for c in str(m.content or "")) >= 5),
            None,
        )))) if rt in ("both", key) else None
        for key in ("places", "food")
    }
    trace = [
        AgentStepTrace(
            speaker=getattr(msg, "name", None) or msg.type,
            step_type="tool_call" if tcs else msg.type,
            content=", ".join(f"{tc['name']}({tc.get('args', {})})" for tc in tcs) if tcs else str(msg.content).strip(),
        )
        for msg in messages
        if (tcs := getattr(msg, "tool_calls", None) or []) or str(msg.content).strip()
    ]
    if missing := [k for k in ("places", "food") if rt in ("both", k) and not outputs[k]]:
        status = (
            f"{'Places' if missing[0] == 'food' else 'Food'} recommendations are ready, but {missing[0]}_agent returned no valid recommendations."
            if rt == "both" and len(missing) == 1
            else f"No valid {' or '.join(missing)} recommendations were returned."
        )
        trace.append(AgentStepTrace(speaker="discovery_supervisor", step_type="ai", content=status))

    metrics: dict[str, int | float] = {"total_seconds": total_seconds}
    if hasattr(llm, "get_metrics"):
        metrics.update(llm.get_metrics())
    metrics.update(get_tool_metrics())
    return DiscoveryResult(
        request=request,
        response=DiscoveryResponse(places_recommendations=outputs["places"], food_recommendations=outputs["food"]),
        trace=trace, run_id=str(uuid.uuid4()), metrics=metrics,
    )