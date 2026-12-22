"""CLI entrypoint for running the AI Travel Discovery Assistant locally."""
import argparse
import json
import sys
from agents.supervisor import run_discovery_assistant
from core.models import DiscoveryInput
from infra.config import get_settings

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run the AI Travel Discovery Assistant.")
    parser.add_argument("--case", type=int, default=0, help="Sample case index (default: 0)")
    parser.add_argument(
        "--only",
        choices=["places", "food"],
        default=None,
        help="Optionally request only places or only food recommendations",
    )
    args = parser.parse_args()

    settings = get_settings()
    cases = json.loads(settings.sample_cases_path.read_text(encoding="utf-8"))
    if not 0 <= args.case < len(cases):
        print(f"Invalid --case index {args.case}. Choose between 0 and {len(cases) - 1}.")
        sys.exit(1)

    case_data = dict(cases[args.case])
    if args.only is not None:
        case_data["request_type"] = args.only

    request = DiscoveryInput(**case_data)
    print("=== Discovery Input ===")
    print(json.dumps(request.model_dump(mode="json"), indent=2))

    result = run_discovery_assistant(request)

    print("\n=== Execution Trace ===")
    for step in result.trace:
        print(f"[{step.speaker} | {step.step_type}] {step.content}")

    if request.request_type in ("both", "places"):
        print("\n=== Places Recommendations ===")
        print(result.response.places_recommendations or "No places recommendations were returned.")

    if request.request_type in ("both", "food"):
        print("\n=== Food Recommendations ===")
        print(result.response.food_recommendations or "No food recommendations were returned.")

    print("\n=== Run Metadata ===")
    if result.run_id:
        print(f"Run ID: {result.run_id}")
    if result.metrics:
        m = result.metrics
        print(f"Elapsed: {m.get('total_seconds', 0):.2f}s")
        if "llm_calls" in m:
            print(f"LLM calls: {m['llm_calls']} ({m.get('llm_seconds', 0):.2f}s cumulative)")
        if "gemini_calls" in m or "groq_calls" in m:
            print(
                f"Providers: Gemini {m.get('gemini_calls', 0)} ({m.get('gemini_seconds', 0):.2f}s) | "
                f"Groq {m.get('groq_calls', 0)} ({m.get('groq_seconds', 0):.2f}s)"
            )
        if "supervisor_calls" in m:
            print(
                f"Agent turns: supervisor={m.get('supervisor_calls', 0)}, "
                f"places_agent={m.get('places_agent_calls', 0)}, "
                f"food_agent={m.get('food_agent_calls', 0)}"
            )
        print(f"Tool calls: {m.get('tool_calls', 0)}")
        if "web_search_seconds" in m or "place_lookup_seconds" in m:
            print(
                f"Web search: {m.get('web_search_seconds', 0):.2f}s | "
                f"Place lookup: {m.get('place_lookup_seconds', 0):.2f}s | "
                f"Cache hits: {m.get('cache_hits', 0)}"
            )
        print(
            f"External requests: {m.get('external_requests', 0)} "
            f"({m.get('external_seconds', 0):.2f}s cumulative; concurrent lookups count individually)"
        )
        if m.get("fallback_count"):
            print(
                f"Provider fallbacks: {m['fallback_count']} "
                f"({m.get('fallback_seconds', 0):.2f}s waited on failed primary)"
            )
    if settings.langsmith_tracing and settings.langsmith_api_key:
        print(f"LangSmith Project: {settings.langsmith_project}")


if __name__ == "__main__":
    main()
