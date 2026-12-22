"""Two-agent LangGraph Supervisor workflow for the AI Travel Discovery Assistant."""
from collections.abc import Callable
import re
import time
import uuid
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END
from langgraph_supervisor import create_supervisor
from agents.tools import get_tool_metrics, reset_tool_metrics
from agents.workers import create_workers
from core.models import AgentStepTrace, DiscoveryInput, DiscoveryResponse, DiscoveryResult
from infra.config import get_settings
from infra.llm import get_llm

SUPERVISOR_PROMPT = """You are discovery_supervisor for the AI Travel Discovery Assistant, coordinating `places_agent` and `food_agent`.
Follow `Request Type` strictly:
- `places`: call `transfer_to_places_agent` once.
- `food`: call `transfer_to_food_agent` once.
- `both`: call `transfer_to_places_agent` first; after it finishes, call `transfer_to_food_agent` once. Mentioning food in `places_agent`'s response never counts as completing `food`.
Do not call the same specialist twice."""

_BLOCKED_PREFIXES = ("ticket price", "entrance fee", "price:", "price :", "source:", "source :", "source url")
_MAPS_RE = re.compile(
    r"\[[^\]]*\]\(\s*<?(https://www\.google\.com/maps/[^\s)<>\"']+)>?\s*\)|<?(https://www\.google\.com/maps/[^\s)<>\]\"']+)>?"
)
_REQ_TYPE_RE = re.compile(r"^- Request Type:\s*(places|food|both)\s*$", re.MULTILINE)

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

def _after_specialist(state: dict) -> str:
    """Stop once all requested specialists have responded; otherwise return to supervisor."""
    msgs = state.get("messages", [])
    req = next((m[1] for msg in msgs if isinstance(msg, HumanMessage) and (m := _REQ_TYPE_RE.search(str(msg.content)))), "both")
    required = {"places_agent", "food_agent"} if req == "both" else {f"{req}_agent"}
    done = {msg.name for msg in msgs if isinstance(msg, AIMessage) and msg.name in required and not msg.tool_calls}
    return END if required <= done else "discovery_supervisor"

def build_discovery_graph(llm: BaseChatModel):
    """Build and compile the sequential two-agent LangGraph Supervisor workflow."""
    builder = create_supervisor(
        agents=create_workers(llm), model=llm, prompt=SUPERVISOR_PROMPT,
        supervisor_name="discovery_supervisor", output_mode="last_message", include_agent_name="inline",
    )
    for agent_name in ("places_agent", "food_agent"):
        builder.edges.discard((agent_name, "discovery_supervisor"))
        builder.add_conditional_edges(agent_name, _after_specialist, ["discovery_supervisor", END])
    return builder.compile()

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
    graph = build_discovery_graph(llm)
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
        key: clean_recommendation_lines(_format_google_maps_links(next(
            (str(m.content).strip() for m in reversed(messages)
             if isinstance(m, AIMessage) and m.name == f"{key}_agent" and not m.tool_calls and sum(c.isalnum() for c in str(m.content or "")) >= 5),
            None,
        ))) if rt in ("both", key) else None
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