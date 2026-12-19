"""CLI entrypoint for running the AI Travel Planner locally."""
import argparse
import json
import sys
from agents.supervisor import run_travel_planner
from core.models import TripInput
from infra.config import get_settings

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AI Travel Planning Agent.")
    parser.add_argument("--case", type=int, default=0, help="Sample case index (default: 0)")
    args = parser.parse_args()

    settings = get_settings()
    cases = json.loads(settings.sample_cases_path.read_text(encoding="utf-8"))
    if not 0 <= args.case < len(cases):
        print(f"Invalid --case index {args.case}. Choose between 0 and {len(cases) - 1}.")
        sys.exit(1)

    trip = TripInput(**cases[args.case])
    print("=== Requested Trip ===")
    print(json.dumps(trip.model_dump(mode="json"), indent=2))

    result = run_travel_planner(trip)

    print("\n=== Execution Trace ===")
    for step in result.trace:
        print(f"[{step.speaker} | {step.step_type}] {step.content}")

    print("\n=== Final Result ===")
    print(
        json.dumps(
            {
                "budget": result.budget.model_dump() if result.budget else None,
                "plan": result.plan.model_dump(),
            },
            indent=2,
        )
    )

    print("\n=== Run Metadata ===")
    if result.run_id:
        print(f"Run ID: {result.run_id}")
    if settings.langsmith_tracing and settings.langsmith_api_key:
        print(f"LangSmith Project: {settings.langsmith_project}")


if __name__ == "__main__":
    main()
    