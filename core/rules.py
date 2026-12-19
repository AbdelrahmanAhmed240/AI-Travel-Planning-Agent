"""Deterministic rules.
Keeping budget rules and thresholds in pure Python,
so they cannot be hallucinated and can be tested in milliseconds.
"""
from typing import Literal

BUDGET_ECONOMY_LIMIT = 100.0
BUDGET_MIDRANGE_LIMIT = 250.0
CONTINGENCY_RATE = 0.10

def get_budget_tier(
    budget: float, days: int, travelers: int, currency: str = "USD"
) -> Literal["budget", "mid-range", "luxury", "unknown"]:
    """Return the deterministic budget tier for USD budgets, or 'unknown' for other currencies."""
    if budget <= 0 or days <= 0 or travelers <= 0:
        raise ValueError("budget, days, and travelers must be positive")
    if currency.strip().upper() != "USD":
        return "unknown"

    daily_per_person = budget / (days * travelers)
    if daily_per_person <= BUDGET_ECONOMY_LIMIT:
        return "budget"
    if daily_per_person <= BUDGET_MIDRANGE_LIMIT:
        return "mid-range"
    return "luxury"

def compute_budget_metrics(
    budget: float,
    estimated_cost: float,
    days: int,
    travelers: int,
    contingency_rate: float = CONTINGENCY_RATE,
) -> dict[str, float | bool]:
    """Calculate total cost, remaining budget, per-day cost, per-person cost, and budget status."""
    if budget <= 0 or estimated_cost < 0 or days <= 0 or travelers <= 0:
        raise ValueError("budget, days, travelers must be positive and estimated_cost non-negative")

    total_cost = round(estimated_cost * (1 + contingency_rate), 2)
    remaining_budget = round(budget - total_cost, 2)
    cost_per_day = round(total_cost / days, 2)
    cost_per_person = round(total_cost / travelers, 2)

    return {
        "total_budget": budget,
        "total_cost": total_cost,
        "remaining_budget": remaining_budget,
        "cost_per_day": cost_per_day,
        "cost_per_person": cost_per_person,
        "is_within_budget": total_cost <= budget,
    }

def evaluate_review_requirements(
    remaining_budget: float, status: str, risk_level: str
) -> tuple[str, bool]:
    """Determine deterministic review requirements based on budget, status, and risk level."""
    reasons: list[str] = []
    if remaining_budget < 0 or status == "over_budget":
        reasons.append("Estimated cost exceeds budget")
    if risk_level == "high":
        reasons.append("High risk level")

    if not reasons:
        return "No additional review required", False
    return ", ".join(reasons), True