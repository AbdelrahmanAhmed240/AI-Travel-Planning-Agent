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

    if result.response.places_recommendations:
        print("\n=== Places Recommendations ===")
        print(result.response.places_recommendations)

    if result.response.food_recommendations:
        print("\n=== Food Recommendations ===")
        print(result.response.food_recommendations)

    print("\n=== Run Metadata ===")
    if result.run_id:
        print(f"Run ID: {result.run_id}")
    if result.metrics:
        m = result.metrics
        print(f"Elapsed: {m.get('total_seconds', 0):.2f}s")
        print(f"LLM calls: {m.get('llm_calls', 0)} ({m.get('llm_seconds', 0):.2f}s cumulative)")
        print(f"Tool calls: {m.get('tool_calls', 0)}")
        print(
            f"External requests: {m.get('external_requests', 0)} "
            f"({m.get('external_seconds', 0):.2f}s cumulative)"
        )
        print(
            f"Groq retries: {m.get('retry_count', 0)} "
            f"({m.get('retry_wait_seconds', 0):.2f}s waited)"
        )
    if settings.langsmith_tracing and settings.langsmith_api_key:
        print(f"LangSmith Project: {settings.langsmith_project}")


if __name__ == "__main__":
    main()
