from __future__ import annotations

import asyncio
import json
import sys
from types import SimpleNamespace

import pytest

from survive_somehow.ai.models import GameActionIntent
from survive_somehow.ai.openai_provider import OpenAIProvider, OpenAIProviderError, openai_strict_schema
from survive_somehow.models import SemanticActionPlan
from survive_somehow.ai.usage_guard import OpenAIUsageGuard


def test_openai_schema_is_strict_and_requires_all_fields():
    schema = openai_strict_schema(GameActionIntent)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    assert "minLength" not in json.dumps(schema)
    assert "maxLength" not in json.dumps(schema)
    assert schema["properties"]["action_type"]["enum"][-1] == "improvised"
    assert "improvised_goal" in schema["required"]
    assert "improvised_method" in schema["required"]
    assert schema["properties"]["improvised_item_ids"]["type"] == "array"


def test_narration_schema_includes_suggestions_in_strict_supported_shape():
    from survive_somehow.ai.models import NarrationOutput

    schema = openai_strict_schema(NarrationOutput)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    assert "suggested_actions" in schema["properties"]
    assert "maxItems" not in json.dumps(schema)
    suggested = schema["$defs"]["SuggestedAction"]
    assert suggested["additionalProperties"] is False
    assert set(suggested["required"]) == set(suggested["properties"])


def test_semantic_action_schema_normalizes_nested_world_operation_definition():
    schema = openai_strict_schema(SemanticActionPlan)
    operation = schema["$defs"]["WorldOperation"]

    assert operation["type"] == "object"
    assert operation["additionalProperties"] is False
    assert set(operation["required"]) == set(operation["properties"])
    assert set(operation["required"]) == {
        "kind", "method", "target_ref", "destination_ref", "tool_refs", "details", "duration_seconds"
    }
    assert "default" not in json.dumps(schema)

    def assert_every_object_is_strict(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                properties = node.get("properties", {})
                assert node.get("additionalProperties") is False
                assert set(node.get("required", [])) == set(properties)
            for value in node.values():
                assert_every_object_is_strict(value)
        elif isinstance(node, list):
            for value in node:
                assert_every_object_is_strict(value)

    assert_every_object_is_strict(schema)


def install_fake_openai(monkeypatch, response=None, error=None):
    calls = []
    clients = []

    class FakeCompletions:
        async def create(self, **kwargs):
            calls.append(kwargs)
            if error:
                raise error
            return response

    class FakeClient:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs
            clients.append(self)
            self.chat = SimpleNamespace(completions=FakeCompletions())

        async def close(self):
            return None

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=FakeClient))
    return calls, clients


def make_response(content: str, finish_reason="stop"):
    usage = SimpleNamespace(prompt_tokens=120, completion_tokens=45, total_tokens=165)
    message = SimpleNamespace(content=content, refusal=None)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage, model="gpt-5.4-mini-2026-03-17", id="req_test")


def test_openai_provider_uses_pinned_model_strict_json_and_zero_sdk_retries(monkeypatch, tmp_path):
    payload = {
        "action_type": "search",
        "destination_id": "",
        "target_id": "",
        "item_id": "",
        "npc_id": "",
        "approach": "normal",
        "duration_seconds": 0,
        "intent_summary": "Search the current location.",
        "needs_clarification": False,
        "clarification_question": "",
    }
    calls, clients = install_fake_openai(monkeypatch, response=make_response(json.dumps(payload)))
    guard = OpenAIUsageGuard(ledger_path=tmp_path / "usage.json")
    provider = OpenAIProvider(api_key="test-key", usage_guard=guard)

    result = asyncio.run(provider.generate_structured(
        system_prompt="Be exact.",
        user_prompt="Search here.",
        output_model=GameActionIntent,
        schema_name="ss_game_action",
    ))
    request = calls[0]
    assert clients[0].init_kwargs["max_retries"] == 0
    assert request["model"] == "gpt-5.4-mini-2026-03-17"
    assert "max_completion_tokens" not in request
    assert request["reasoning_effort"] == "none"
    assert request["response_format"]["json_schema"]["strict"] is True
    assert result.provider == "openai"
    assert result.input_tokens == 120
    assert guard.session_summary["requests"] == 1


def test_openai_provider_turns_length_finish_reason_into_clear_error(monkeypatch, tmp_path):
    calls, _clients = install_fake_openai(monkeypatch, response=make_response("{", finish_reason="length"))
    provider = OpenAIProvider(
        api_key="test-key",
        usage_guard=OpenAIUsageGuard(ledger_path=tmp_path / "usage.json"),
    )
    with pytest.raises(OpenAIProviderError, match="output-token limit"):
        asyncio.run(provider.generate_structured(
            system_prompt="Be exact.",
            user_prompt="Do it.",
            output_model=GameActionIntent,
            schema_name="ss_game_action",
        ))
    assert len(calls) == 1


def test_openai_provider_does_not_retry_api_errors(monkeypatch, tmp_path):
    calls, _clients = install_fake_openai(monkeypatch, error=RuntimeError("temporary API failure"))
    provider = OpenAIProvider(
        api_key="test-key",
        usage_guard=OpenAIUsageGuard(ledger_path=tmp_path / "usage.json"),
    )
    with pytest.raises(OpenAIProviderError, match="temporary API failure"):
        asyncio.run(provider.generate_structured(
            system_prompt="Be exact.",
            user_prompt="Do it.",
            output_model=GameActionIntent,
            schema_name="ss_game_action",
        ))
    assert len(calls) == 1


def test_openai_provider_sends_recursive_strict_schema_for_semantic_action_plan(monkeypatch, tmp_path):
    payload = {
        "intent": "Try to force the jammed service door",
        "summary": "Strike the door latch with the flashlight",
        "operations": [{
            "kind": "apply_force",
            "method": "strike the latch with the flashlight",
            "target_ref": "jammed service door",
            "destination_ref": "",
            "tool_refs": ["flashlight"],
            "details": "Attempt to open the jammed door",
            "duration_seconds": 0,
        }],
        "needs_clarification": False,
        "clarification_question": "",
    }
    calls, _clients = install_fake_openai(monkeypatch, response=make_response(json.dumps(payload)))
    provider = OpenAIProvider(
        api_key="test-key",
        usage_guard=OpenAIUsageGuard(ledger_path=tmp_path / "usage.json"),
    )
    result = asyncio.run(provider.generate_structured(
        system_prompt="Plan the player's action.",
        user_prompt="Use my flashlight to open the jammed door.",
        output_model=SemanticActionPlan,
        schema_name="ss_semantic_action_plan",
    ))
    sent_schema = calls[0]["response_format"]["json_schema"]["schema"]
    operation_schema = sent_schema["$defs"]["WorldOperation"]
    assert operation_schema["additionalProperties"] is False
    assert set(operation_schema["required"]) == set(operation_schema["properties"])
    assert "method" in operation_schema["required"]
    assert result.provider == "openai"


def test_openai_provider_default_timeout_is_ninety_seconds(monkeypatch, tmp_path):
    _calls, clients = install_fake_openai(monkeypatch, response=make_response("{}"))
    OpenAIProvider(api_key="test-key", usage_guard=OpenAIUsageGuard(ledger_path=tmp_path / "usage.json"))
    assert clients[0].init_kwargs["timeout"] == 90.0
    assert clients[0].init_kwargs["max_retries"] == 0


def test_openai_provider_never_sends_an_application_output_token_cap(monkeypatch, tmp_path):
    calls, _clients = install_fake_openai(monkeypatch, response=make_response("{}"))
    provider = OpenAIProvider(
        api_key="test-key",
        usage_guard=OpenAIUsageGuard(ledger_path=tmp_path / "usage.json"),
    )
    asyncio.run(provider.generate_structured(
        system_prompt="Be exact.",
        user_prompt="Plan the player's request.",
        output_model=SemanticActionPlan,
        schema_name="ss_semantic_action_plan",
    ))
    assert "max_completion_tokens" not in calls[0]

