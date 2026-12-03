"""Strict LLM contracts used by the playable AI game mode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GameActionIntent(BaseModel):
    """A natural-language request normalized to a safe, engine-level action.

    ``duration_seconds=0`` means the player did not specify a wait duration and
    the deterministic engine should use its configured default.
    """

    model_config = ConfigDict(extra="forbid")

    action_type: Literal[
        "move",
        "inspect",
        "search",
        "interact",
        "use_item",
        "help_npc",
        "rest",
        "wait",
        "unsupported",
        "improvised",
    ]
    destination_id: str = Field(
        max_length=120,
        description="Immediate adjacent destination ID for move; otherwise empty.",
    )
    target_id: str = Field(
        max_length=120,
        description="Local object or NPC target ID when applicable; otherwise empty.",
    )
    item_id: str = Field(max_length=120, description="Inventory item ID for use_item; otherwise empty.")
    npc_id: str = Field(max_length=120, description="Local NPC ID for help_npc; otherwise empty.")
    approach: Literal["normal", "walk", "run", "careful", "drive"]
    duration_seconds: int = Field(
        ge=0,
        le=300,
        description="Wait duration in seconds; use 0 when not specified or not a wait action.",
    )
    intent_summary: str = Field(
        min_length=1,
        max_length=240,
        description="One concise sentence describing the player's intended action.",
    )
    needs_clarification: bool
    clarification_question: str = Field(max_length=300)
    improvised_goal: Literal[
        "water_escape", "traverse", "force_object", "signal_rescue", "take_cover", "other"
    ] = "other"
    improvised_method: str = Field(default="", max_length=100)
    improvised_target: str = Field(default="", max_length=120)
    improvised_target_id: str = Field(default="", max_length=120)
    improvised_destination_id: str = Field(default="", max_length=120)
    improvised_item_ids: list[str] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def fields_match_action_type(self) -> "GameActionIntent":
        if self.needs_clarification and not self.clarification_question.strip():
            raise ValueError("clarification_question is required when needs_clarification is true")
        if not self.needs_clarification and self.clarification_question:
            raise ValueError("clarification_question must be empty when needs_clarification is false")

        required_field = {
            "move": "destination_id",
            "interact": "target_id",
            "use_item": "item_id",
            "help_npc": "npc_id",
        }.get(self.action_type)
        if required_field and not getattr(self, required_field) and not self.needs_clarification:
            raise ValueError(f"{required_field} is required for action_type={self.action_type!r}")

        allowed_fields = {
            "move": {"destination_id"},
            "inspect": {"target_id"},
            "search": set(),
            "interact": {"target_id"},
            "use_item": {"item_id", "target_id"},
            "help_npc": {"npc_id"},
            "rest": set(),
            "wait": set(),
            "unsupported": set(),
            "improvised": set(),
        }[self.action_type]
        for field_name in ("destination_id", "target_id", "item_id", "npc_id"):
            value = getattr(self, field_name)
            if value and field_name not in allowed_fields:
                raise ValueError(f"{field_name} is not applicable to action_type={self.action_type!r}")

        improvised_values_present = bool(
            self.improvised_method
            or self.improvised_target
            or self.improvised_target_id
            or self.improvised_destination_id
            or self.improvised_item_ids
            or self.improvised_goal != "other"
        )
        if self.action_type == "improvised":
            if not self.improvised_method.strip():
                raise ValueError("improvised_method is required for improvised actions")
            if len(self.improvised_item_ids) != len(set(self.improvised_item_ids)):
                raise ValueError("improvised_item_ids cannot contain duplicates")
            if self.improvised_goal == "traverse" and not self.improvised_destination_id:
                raise ValueError("improvised traverse requires improvised_destination_id")
            if self.improvised_goal == "force_object" and not self.improvised_target_id:
                raise ValueError("improvised force_object requires improvised_target_id")
            if self.improvised_goal in {"water_escape", "signal_rescue", "take_cover"}:
                if self.improvised_target_id or self.improvised_destination_id:
                    raise ValueError(f"{self.improvised_goal} does not accept target/destination IDs")
        elif improvised_values_present:
            raise ValueError("improvised fields are only valid for action_type='improvised'")

        if self.action_type == "wait":
            if self.duration_seconds != 0 and not 15 <= self.duration_seconds <= 300:
                raise ValueError("wait duration must be 0 (default) or between 15 and 300 seconds")
        elif self.duration_seconds != 0:
            raise ValueError("duration_seconds is only valid for wait actions")

        if self.action_type != "move" and self.approach != "normal":
            raise ValueError("approach is only applicable to move actions")
        return self


class SuggestedAction(BaseModel):
    """Player-facing wording for one engine-approved candidate action."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(min_length=1, max_length=160)
    label: str = Field(min_length=3, max_length=90)
    hint: str = Field(min_length=3, max_length=180)


class NarrationOutput(BaseModel):
    """Narration plus suggestions restricted to engine-generated candidates."""

    model_config = ConfigDict(extra="forbid")

    narration: str = Field(min_length=8, max_length=240)
    tone: Literal["tense", "urgent", "hopeful", "relieved", "grim", "wry"]
    suggested_actions: list[SuggestedAction] = Field(default_factory=list)

    @model_validator(mode="after")
    def suggestion_ids_are_unique(self) -> "NarrationOutput":
        candidate_ids = [item.candidate_id for item in self.suggested_actions]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("suggested_actions cannot contain duplicate candidate_id values")
        if len(candidate_ids) > 3:
            raise ValueError("suggested_actions cannot contain more than three choices")
        return self


class RunRecapOutput(BaseModel):
    """Optional story recap grounded in the completed run event log."""

    model_config = ConfigDict(extra="forbid")

    tagline: str = Field(min_length=4, max_length=100)
    summary: str = Field(min_length=40, max_length=650)


@dataclass(slots=True)
class LLMResponse:
    """Normalized response returned by the sole supported OpenAI provider."""

    provider: str
    model: str
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    request_id: str | None = None
    finish_reason: str | None = None
    raw_metadata: dict[str, Any] | None = None
