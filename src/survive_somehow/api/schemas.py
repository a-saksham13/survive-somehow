"""HTTP request and response schemas for the public single-player API."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..models import DifficultyLevel, GameAction


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateSessionRequest(APIModel):
    scenario_id: str = Field(default="sinking_cruise_ship", min_length=2, max_length=64)
    seed: int = 42
    difficulty: DifficultyLevel = DifficultyLevel.NORMAL
    dynamic_events: bool = True


class ActionSubmission(APIModel):
    """Submit either a structured engine action or free-text player intent."""

    action: GameAction | None = None
    player_text: str | None = Field(default=None, min_length=1, max_length=22_000)
    expected_turn_number: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def exactly_one_action_form(self) -> "ActionSubmission":
        if (self.action is None) == (self.player_text is None):
            raise ValueError("Supply exactly one of action or player_text.")
        if self.player_text is not None and not self.player_text.strip():
            raise ValueError("player_text cannot be blank.")
        return self


class ScenarioResponse(APIModel):
    id: str
    version: int
    title: str
    category: str
    description: str
    tags: list[str]
    mechanic_ids: list[str]
    chaos_level: int = Field(ge=1, le=5)
    location_count: int = Field(ge=1)


class SessionCreatedResponse(APIModel):
    session_id: str
    guest_token: str = Field(min_length=40, max_length=256)
    scenario_id: str
    scenario_version: int
    status: str
    turn_number: int
    snapshot: dict[str, Any]


class SessionStateResponse(APIModel):
    session_id: str
    scenario_id: str
    scenario_version: int
    status: str
    turn_number: int
    snapshot: dict[str, Any]
    presentation: dict[str, Any] = Field(default_factory=dict)


class ActionResponse(APIModel):
    session_id: str
    status: str
    turn_number: int
    state: dict[str, Any]
    action_result: dict[str, Any] | None = None
    game_result: dict[str, Any] | None = None
    needs_clarification: bool = False
    clarification_question: str | None = None
    intent_summary: str | None = None
    used_planner: bool = False
