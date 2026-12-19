"""Supervisor orchestration graph and the main run_travel_planner() entrypoint."""
import json
import re
import uuid
from typing import Literal
from urllib.parse import urlparse
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph_supervisor import create_supervisor
from pydantic import BaseModel, Field
from agents.workers import create_workers
from core.models import AgentStepTrace, BudgetMetrics, TravelPlan, TravelPlanResult, TripInput
from core.rules import compute_budget_metrics, evaluate_review_requirements, get_budget_tier
from infra.config import get_settings
from infra.llm import get_groq_llm

WORKER_ORDER = ("research_agent", "food_agent", "itinerary_agent")
BLOCKED_DOMAINS = (
    "youtube.com", "youtu.be", "tripadvisor.", "viator.", "getyourguide.", "klook.",
    "reddit.", "wikipedia.", "booking.", "expedia.", "rome.info", "colosseum-rome.co",
    "rome2rio.", "omio.", "raileurope.", "transit.land",
)
OFFICIAL_HINTS = (
    ".gov", ".gouv", ".gob", ".go.", "atac", "trenitalia", "tfl", "ratp", "sncf",
    "bahn", "renfe", "amtrak", "mta", "transit", "transport", "mobility", "rail", "metro",
)
TRANSPORT_RE = re.compile(
    r"roma pass|transport pass|transit pass|metro pass|bus pass|rail pass|"
    r"public[- ]transport|metro station|train ticket|bus ticket|taxi fare|"
    r"travel time|all transport covered|transport app|atac app|metro/bus",
    re.IGNORECASE,
)

SUPERVISOR_PROMPT = """You are the Travel Planning Supervisor managing research_agent, food_agent, and itinerary_agent.
- For complete trips, delegate one at a time in order: research_agent, food_agent, then itinerary_agent. Never repeat a completed worker in the same turn.
- Each worker returns a concise summary (not raw tool logs); pass forward key findings, coordinates, verified prices, and source URLs.
- For specific questions or itinerary edits, delegate only to the worker(s) needed.
- Never invent places, prices, opening hours, URLs, or booking availability; use "price unavailable" when unverified.
- Exclude transportation planning completely (no passes, routes, fares, travel times, or transit apps). External booking links only; never book.
- End with a Transportation section stating transportation planning is not included and sharing the verified official transport authority URL (or stating it is unavailable)."""

class _PlanDraft(BaseModel):
    """Schema used to convert the supervisor summary into a typed TravelPlan."""

    risk_level: Literal["low", "medium", "high"] = Field(default="medium")
    itinerary_summary: str
    recommended_next_steps: str

def _read_budget_json(raw: str) -> dict | None:
    """Return parsed budget JSON only when calculate_trip_budget succeeded."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if isinstance(data, dict) and "error" not in data and isinstance(data.get("metrics"), dict):
        return data
    return None

class _ToolCapture(BaseCallbackHandler):
    """Captures the budget tool result and search_web URLs under output_mode='last_message'."""

    def __init__(self) -> None:
        self.budget_result: dict | None = None
        self.search_entries: list[tuple[str, str]] = []

    def on_tool_end(self, output, *, name: str | None = None, **kwargs) -> None:
        text = str(getattr(output, "content", output))
        if name == "calculate_trip_budget":
            if parsed := _read_budget_json(text):
                self.budget_result = parsed
        elif name == "search_web":
            self.search_entries.extend(
                (line, m.group(1))
                for line in text.splitlines()
                if (m := re.search(r"\(URL:\s*(https?://[^\s)]+)\)", line))
            )

def _block_repeat_handoff(state: dict) -> dict:
    """Redirect or block repeated handoffs to workers already completed in this turn."""
    messages = state.get("messages", [])
    if not messages or not isinstance(messages[-1], AIMessage) or not messages[-1].tool_calls:
        return {}

    last_human = max((i for i, m in enumerate(messages[:-1]) if isinstance(m, HumanMessage)), default=-1)
    completed = {
        m.name
        for m in messages[last_human + 1 : -1]
        if isinstance(m, AIMessage) and m.name in WORKER_ORDER and str(m.content).strip()
    }
    remaining = [w for w in WORKER_ORDER if w not in completed]
    last = messages[-1]
    updated_calls, blocked = [], []
    changed = False

    for tc in last.tool_calls:
        name = tc.get("name", "")
        if name.startswith("transfer_to_") and name.removeprefix("transfer_to_") in completed:
            changed = True
            if remaining:
                updated_calls.append({**tc, "name": f"transfer_to_{remaining.pop(0)}", "args": {}})
                continue
            blocked.append(ToolMessage(content="All workers completed. Write the final summary now.", tool_call_id=tc["id"], name=name))
        updated_calls.append(tc)

    if not changed:
        return {}
    return {"messages": blocked} if blocked else {"messages": [last.model_copy(update={"tool_calls": updated_calls})]}

def _apply_transport_policy(
    summary: str,
    next_steps: str,
    search_entries: list[tuple[str, str]],
    messages: list[BaseMessage],
) -> tuple[str, str]:
    """Strip excluded transport items and append the disclaimer with a verified official URL if found."""
    def _clean(text: str) -> str:
        lines = []
        for line in text.splitlines():
            kept = [p for p in re.split(r"(?<=[.!?])\s+(?=\S)", line.strip()) if p and not TRANSPORT_RE.search(p)]
            if kept:
                lines.append(" ".join(kept))
        return "\n".join(lines).strip()

    candidates = list(search_entries) or [
        (str(m.content), url)
        for m in messages
        if isinstance(m, AIMessage) and m.name == "research_agent"
        for url in re.findall(r"https?://[^\s)>\"']+", str(m.content))
    ]
    official_url = None
    for context, raw_url in candidates:
        url = raw_url.rstrip(".,;:)")
        parsed = urlparse(url)
        host = parsed.netloc.lower()
        if parsed.scheme in ("http", "https") and host and not any(b in host for b in BLOCKED_DOMAINS):
            if any(h in f"{host} {context}".lower() for h in OFFICIAL_HINTS):
                official_url = url
                break

    body = re.split(r"\n*\s*transportation\s*:", summary, maxsplit=1, flags=re.IGNORECASE)[0]
    clean_next = _clean(next_steps) or "Review verified source and external booking links directly; availability is not guaranteed."
    link_note = (
        f"For official transportation information, visit: {official_url}"
        if official_url
        else "An official transportation website link is currently unavailable."
    )
    note = f"Transportation: Transportation planning is not included in this itinerary or trip budget. {link_note}"
    return f"{_clean(body)}\n\n{note}".strip(), clean_next

def build_travel_graph(llm: BaseChatModel):
    """Build and compile the LangGraph Supervisor workflow."""
    return create_supervisor(
        create_workers(llm),
        model=llm,
        prompt=SUPERVISOR_PROMPT,
        supervisor_name="travel_supervisor",
        output_mode="last_message",
        include_agent_name="inline",
        post_model_hook=_block_repeat_handoff,
    ).compile()

def format_trip_prompt(trip: TripInput) -> str:
    """Format a TripInput into a prompt for the Supervisor."""
    start_date = str(trip.start_date) if trip.start_date else "Not specified"
    notes = f"\n- Additional Notes: {trip.notes}" if trip.notes else ""
    return (
        f"Plan a trip with the following details:\n"
        f"- Destination: {trip.destination}\n"
        f"- Duration: {trip.days} days\n"
        f"- Start Date: {start_date}\n"
        f"- Budget: {trip.budget:,.2f} {trip.currency}\n"
        f"- Travelers: {trip.travelers}\n"
        f"- Interests: {trip.interests}{notes}"
    )

def extract_trace(messages: list[BaseMessage]) -> list[AgentStepTrace]:
    """Convert LangGraph messages into a readable trace for UI/CLI."""
    trace: list[AgentStepTrace] = []
    for msg in messages:
        speaker = getattr(msg, "name", None) or msg.type
        tool_calls = getattr(msg, "tool_calls", None) or []
        if tool_calls:
            calls = ", ".join(f"{tc['name']}({tc.get('args', {})})" for tc in tool_calls)
            trace.append(AgentStepTrace(speaker=speaker, step_type="tool_call", content=calls))
        elif content := str(msg.content).strip():
            trace.append(AgentStepTrace(speaker=speaker, step_type=msg.type, content=content))
    return trace

def run_travel_planner(
    trip: TripInput,
    llm: BaseChatModel | None = None,
    history: list[BaseMessage] | None = None,
) -> TravelPlanResult:
    """Run the Supervisor graph and return a validated TravelPlanResult."""
    llm = llm or get_groq_llm()

    tracker = _ToolCapture()
    graph = build_travel_graph(llm)
    messages = [*(history or []), HumanMessage(content=format_trip_prompt(trip))]
    try:
        state = graph.invoke(
            {"messages": messages},
            config={
                "callbacks": [tracker],
                "recursion_limit": get_settings().max_agent_steps,
            },
        )
    except TypeError:
        state = graph.invoke({"messages": messages})
    out_messages = state.get("messages", [])
    final_text = str(out_messages[-1].content).strip() if out_messages else ""

    try:
        draft = llm.with_structured_output(_PlanDraft).invoke(
            "Convert this travel supervisor summary into a structured plan. "
            "Do not include transportation passes, fares, routes, travel times, or transit apps.\n\n"
            f"{final_text}"
        )
    except Exception:
        draft = _PlanDraft(
            itinerary_summary=final_text,
            recommended_next_steps="Review source and external booking links directly; availability is not guaranteed.",
        )

    budget_result = tracker.budget_result or next(
        (
            parsed
            for m in reversed(out_messages)
            if isinstance(m, ToolMessage) and m.name == "calculate_trip_budget"
            and (parsed := _read_budget_json(str(m.content)))
        ),
        None,
    )

    summary = draft.itinerary_summary
    budget: BudgetMetrics | None = None
    if budget_result is not None:
        vc = budget_result.get("verified_cost")
        if isinstance(vc, (int, float)) and not isinstance(vc, bool) and vc >= 0:
            budget = BudgetMetrics(**compute_budget_metrics(trip.budget, float(vc), trip.days, trip.travelers))
        else:
            candidate = BudgetMetrics(**budget_result["metrics"])
            if abs(candidate.total_budget - trip.budget) < 1e-6:
                budget = candidate

    if budget is not None:
        status: Literal["feasible", "over_budget", "budget_unavailable"] = (
            "feasible" if budget.is_within_budget else "over_budget"
        )
        _, need_review = evaluate_review_requirements(budget.remaining_budget, status, draft.risk_level)
    else:
        status, need_review = "budget_unavailable", True
        summary = f"{summary}\n\nBudget: Deterministic budget calculation is unavailable because calculate_trip_budget did not complete.".strip()

    final_summary, clean_next_steps = _apply_transport_policy(
        summary, draft.recommended_next_steps, tracker.search_entries, out_messages
    )
    plan = TravelPlan(
        status=status,
        risk_level=draft.risk_level,
        budget_tier=get_budget_tier(trip.budget, trip.days, trip.travelers, trip.currency),
        need_human_review=need_review,
        itinerary_summary=final_summary,
        recommended_next_steps=clean_next_steps,
    )
    return TravelPlanResult(trip=trip, budget=budget, plan=plan, trace=extract_trace(out_messages), run_id=str(uuid.uuid4()))