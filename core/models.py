from typing import Literal
from pydantic import BaseModel, Field
from datetime import date

class TripInput(BaseModel):
    """Input describing a user's travel planning request."""

    start_date: date | None = None
    currency: str = "USD"
    destination: str = Field(..., description="Target city or country for the trip")
    days: int = Field(..., gt=0, description="Number of trip days")
    budget: float = Field(..., gt=0, description="Total trip budget")
    travelers: int = Field(default=1, ge=1, description="Number of travelers")
    interests: str = Field(..., description="Traveler interests such as history, food, or nature")
    notes: str = Field(default="", description="Optional preferences or itinerary changes")

class BudgetMetrics(BaseModel):
    """Trip cost calculations produced by deterministic tools."""

    total_budget: float = Field(..., description="User-provided total trip budget")
    total_cost: float = Field(..., description="Estimated total trip cost including contingency")
    remaining_budget: float = Field(..., description="Remaining budget after estimated costs")
    cost_per_day: float = Field(..., description="Estimated cost per day")
    cost_per_person: float = Field(..., description="Estimated cost per traveler")
    is_within_budget: bool = Field(..., description="True when estimated cost does not exceed budget")

class TravelPlan(BaseModel):
    """Structured travel plan output."""

    status: Literal["feasible", "over_budget", "budget_unavailable"] = Field(..., description="Budget feasibility status")
    risk_level: Literal["low", "medium", "high"] = Field(..., description="Planning risk level")
    budget_tier: Literal["budget", "mid-range", "luxury", "unknown"] = Field(..., description="Deterministic budget tier")
    need_human_review: bool = Field(..., description="True if user confirmation is required before proceeding")
    itinerary_summary: str = Field(..., description="Concise summary of the daily itinerary, key places, and external transportation note")
    recommended_next_steps: str = Field(..., description="Recommended next steps or external booking links without claiming availability")

class AgentStepTrace(BaseModel):
    """Human readable log of one agent or tool step for UI and CLI display."""

    speaker: str = Field(..., description="Name of the agent or tool that produced this step")
    step_type: str = Field(..., description="Type of step, such as 'research', 'food', 'itinerary', or 'calculation'")
    content: str = Field(..., description="Detailed content of the step trace")

class TravelPlanResult(BaseModel):
    """Complete output returned by the travel planner."""

    trip: TripInput
    budget: BudgetMetrics | None = None
    plan: TravelPlan
    trace: list[AgentStepTrace] = Field(default_factory=list)
    run_id: str | None = None