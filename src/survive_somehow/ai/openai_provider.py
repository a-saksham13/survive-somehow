"""The sole hosted LLM integration: OpenAI Chat Completions with strict JSON Schema."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from .models import LLMResponse
from .usage_guard import OpenAIUsageGuard, UsageReservation, usage_guard_from_env


class OpenAIProviderError(RuntimeError):
    """An OpenAI API request failed or returned an unusable response."""


def openai_strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic model into OpenAI's strict Structured Outputs subset.

    Pydantic validation remains authoritative for constraints not included in
    the provider schema (for example min/max string lengths and cross-field
    model validators).
    """

    schema = model.model_json_schema()

    def normalize(node: Any) -> None:
        if isinstance(node, dict):
            # Pydantic emits reusable nested classes under $defs. Walk every
            # branch (including $defs and array items), not only root properties.
            # Strict Structured Outputs requires every property of every object
            # schema to be listed in `required` and every object to forbid extras.
            for key in ("title", "description", "default", "minLength", "maxLength", "minimum", "maximum"):
                node.pop(key, None)
            if node.get("type") == "object":
                properties = node.get("properties", {})
                node["additionalProperties"] = False
                node["required"] = list(properties)
            for value in node.values():
                normalize(value)
        elif isinstance(node, list):
            for value in node:
                normalize(value)

    normalize(schema)
    return schema


class OpenAIProvider:
    provider_name = "openai"
    model_id = "gpt-5.4-mini-2026-03-17"

    def __init__(
        self,
        *,
        api_key: str,
        timeout_seconds: float = 90.0,
        reasoning_effort: str = "none",
        usage_guard: OpenAIUsageGuard | None = None,
    ) -> None:
        if not api_key:
            raise OpenAIProviderError("OPENAI_API_KEY is not set. Add it to .env and retry with --ai.")
        if reasoning_effort not in {"none", "low", "medium", "high", "xhigh"}:
            raise OpenAIProviderError("OPENAI_REASONING_EFFORT must be none, low, medium, high, or xhigh.")
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise OpenAIProviderError("OpenAI SDK missing. Install with `pip install -e '.[ai]'`.") from exc

        self.model = self.model_id
        self.reasoning_effort = reasoning_effort
        self.usage_guard = usage_guard or usage_guard_from_env()
        # Disable the SDK's automatic retries: one hidden retry could double
        # usage. Structured Outputs makes application-level retries unnecessary.
        self.client = AsyncOpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=0)

    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_model: type[BaseModel],
        schema_name: str,
    ) -> LLMResponse:
        schema = openai_strict_schema(output_model)
        reservation = self.usage_guard.reserve(
            input_chars=len(system_prompt) + len(user_prompt),
        )
        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
            "reasoning_effort": self.reasoning_effort,
        }
        # Deliberately do not send max_completion_tokens. The OpenAI account's
        # own model/service limits remain authoritative; the application does
        # not impose an output-token ceiling on plans, narration, or recaps.
        try:
            response = await self.client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            self.usage_guard.settle(reservation)
            raise OpenAIProviderError(f"OpenAI request failed: {exc}") from exc

        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage is not None else None
        self.usage_guard.settle(
            reservation,
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
        )

        choices = getattr(response, "choices", None) or []
        if not choices:
            raise OpenAIProviderError("OpenAI returned no completion choices. No game action was applied.")
        choice = choices[0]
        message = getattr(choice, "message", None)
        refusal = getattr(message, "refusal", None) if message is not None else None
        if refusal:
            raise OpenAIProviderError(f"OpenAI refused the request: {refusal}")
        finish_reason = getattr(choice, "finish_reason", None)
        if finish_reason == "length":
            raise OpenAIProviderError(
                "OpenAI stopped generation at its response output-token limit. "
                "No game action was applied; the application does not set an action-planner token cap."
            )
        content = getattr(message, "content", None) if message is not None else None
        if not isinstance(content, str) or not content.strip():
            raise OpenAIProviderError("OpenAI returned an empty structured response. No game action was applied.")

        return LLMResponse(
            provider=self.provider_name,
            model=getattr(response, "model", None) or self.model,
            text=content,
            input_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
            output_tokens=int(completion_tokens) if completion_tokens is not None else None,
            total_tokens=(
                int(usage.total_tokens)
                if usage is not None and getattr(usage, "total_tokens", None) is not None
                else None
            ),
            request_id=getattr(response, "id", None),
            finish_reason=finish_reason,
        )

    async def close(self) -> None:
        await self.client.close()
