"""Pydantic data models for the AI Travel Discovery Assistant."""
from typing import Literal
from pydantic import BaseModel, Field

class DiscoveryInput(BaseModel):
    """Input describing a destination and user preferences for place and food discovery."""

    destination: str = Field(..., min_length=1, description="Target city or country to explore")
    interests: str = Field(default="", description="Place interests such as history, museums, or architecture")
    food_preference: str = Field(default="", description="Food preferences such as desserts, pizza, sushi, or local food")
    request_type: Literal["both", "places", "food"] = Field(
        default="both",
        description="Whether to discover places, food, or both",
    )
    notes: str = Field(default="", description="Optional additional user preferences")

class DiscoveryResponse(BaseModel):
    """Structured recommendations returned by the discovery agents."""

    places_recommendations: str | None = Field(
        default=None,
        description="Recommended places matching destination and interests",
    )
    food_recommendations: str | None = Field(
        default=None,
        description="Recommended local dishes and food places matching preferences",
    )

class AgentStepTrace(BaseModel):
    """Human-readable log of one agent or tool step for CLI display."""

    speaker: str = Field(..., description="Name of the agent or tool that produced this step")
    step_type: str = Field(..., description="Message type such as 'ai', 'tool', or 'tool_call'")
    content: str = Field(..., description="Content of the step")

class DiscoveryResult(BaseModel):
    """Complete output returned by the AI Travel Discovery Assistant."""

    request: DiscoveryInput
    response: DiscoveryResponse
    trace: list[AgentStepTrace] = Field(default_factory=list)
    run_id: str | None = None
    metrics: dict[str, int | float] = Field(default_factory=dict)