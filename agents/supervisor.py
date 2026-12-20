"""Simple two-agent LangGraph Supervisor workflow for the AI Travel Discovery Assistant."""
import time
import uuid
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph_supervisor import create_supervisor
from agents.tools import get_tool_metrics, reset_tool_metrics
from agents.workers import create_workers
from core.models import AgentStepTrace, DiscoveryInput, DiscoveryResponse, DiscoveryResult
from infra.config import get_settings
from infra.llm import get_groq_llm

SUPERVISOR_PROMPT = """You are discovery_supervisor for the AI Travel Discovery Assistant, coordinating `places_agent` and `food_agent`.
Follow `Request Type` strictly:
- `places`: call `transfer_to_places_agent` once, then give a brief final confirmation.
- `food`: call `transfer_to_food_agent` once, then give a brief final confirmation.
- `both`: execute strictly in sequence: (1) call `transfer_to_places_agent` once, (2) after `places_agent` finishes, call `transfer_to_food_agent` once, (3) only after receiving actual responses from BOTH `places_agent` and `food_agent`, give a brief final confirmation. Mentioning food or desserts in `places_agent`'s response never counts as completing the food task.
Do not call the same specialist twice."""

def build_discovery_graph(llm: BaseChatModel):
    """Build and compile the two-agent LangGraph Supervisor workflow."""
    workers = create_workers(llm)
    workflow = create_supervisor(
        agents=workers,
        model=llm,
        prompt=SUPERVISOR_PROMPT,
        supervisor_name="discovery_supervisor",
        output_mode="last_message",
        include_agent_name="inline",
    )
    return workflow.compile()

def format_discovery_prompt(request: DiscoveryInput) -> str:
    """Format a DiscoveryInput into a clear prompt for discovery_supervisor."""
    lines = [
        "Discover travel recommendations for:",
        f"- Destination: {request.destination}",
        f"- Request Type: {request.request_type}",
    ]
    if request.request_type in ("both", "places"):
        interests = request.interests.strip() or "Popular and interesting local attractions"
        lines.append(f"- Place Interests: {interests}")
    if request.request_type in ("both", "food"):
        food_pref = (
            request.food_preference.strip()
            or "No specific preference (recommend famous local dishes and popular spots)"
        )
        lines.append(f"- Food Preference: {food_pref}")
    if request.notes.strip():
        lines.append(f"- Notes: {request.notes.strip()}")
    return "\n".join(lines)

def extract_trace(messages: list[BaseMessage]) -> list[AgentStepTrace]:
    """Convert LangGraph messages into a readable trace for CLI display."""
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

def _extract_agent_output(messages: list[BaseMessage], agent_name: str) -> str | None:
    """Return the latest non-empty response message produced by a specialist agent."""
    return next(
        (
            str(msg.content).strip()
            for msg in reversed(messages)
            if isinstance(msg, AIMessage)
            and msg.name == agent_name
            and str(msg.content).strip()
            and not msg.tool_calls
        ),
        None,
    )

def run_discovery_assistant(
    request: DiscoveryInput,
    llm: BaseChatModel | None = None,
) -> DiscoveryResult:
    """Run discovery_supervisor and return a validated DiscoveryResult."""
    llm = llm or get_groq_llm()
    reset_tool_metrics()
    if hasattr(llm, "reset_metrics"):
        llm.reset_metrics()

    t0 = time.perf_counter()
    graph = build_discovery_graph(llm)
    state = graph.invoke(
        {"messages": [HumanMessage(content=format_discovery_prompt(request))]},
        config={"recursion_limit": get_settings().max_agent_steps},
    )
    total_seconds = round(time.perf_counter() - t0, 2)
    out_messages = state.get("messages", [])

    places = (
        _extract_agent_output(out_messages, "places_agent")
        if request.request_type in ("both", "places")
        else None
    )
    food = (
        _extract_agent_output(out_messages, "food_agent")
        if request.request_type in ("both", "food")
        else None
    )

    metrics: dict[str, int | float] = {"total_seconds": total_seconds}
    if hasattr(llm, "get_metrics"):
        metrics.update(llm.get_metrics())
    metrics.update(get_tool_metrics())

    return DiscoveryResult(
        request=request,
        response=DiscoveryResponse(
            places_recommendations=places,
            food_recommendations=food,
        ),
        trace=extract_trace(out_messages),
        run_id=str(uuid.uuid4()),
        metrics=metrics,
    )