"""Local OpenAI usage accounting with a prompt-size safety ceiling.

OpenAI Platform project budgets are the user's spending control. This module
tracks local request/token/cost estimates but intentionally does not impose
request-count or USD spending limits that could interrupt a playthrough.
"""

from __future__ import annotations

import json
import math
import os
import threading
import uuid
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


INPUT_USD_PER_MILLION = 0.75
OUTPUT_USD_PER_MILLION = 4.50
DEFAULT_INPUT_CHAR_LIMIT = 22_000
UNKNOWN_OUTPUT_TOKEN_ESTIMATE = 1_000


class UsageGuardError(RuntimeError):
    """A prompt exceeded the configured input-character limit."""


@dataclass(frozen=True, slots=True)
class UsageReservation:
    reservation_id: str
    estimated_usd: float
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0


class OpenAIUsageGuard:
    """Track OpenAI usage without local request-count or spending clamps.

    A prompt longer than ``max_input_chars`` is rejected before transmission.
    All other requests proceed regardless of historical/session estimates.
    The JSON ledger is accounting-only: if it is missing, corrupt or unwritable,
    the API request still proceeds and the current process retains in-memory
    accounting. Existing historical ledger data is never reset by this class.
    """

    def __init__(
        self,
        *,
        max_requests_per_session: int | None = None,
        max_requests_per_day: int | None = None,
        max_session_usd: float | None = None,
        max_daily_usd: float | None = None,
        max_input_chars: int = DEFAULT_INPUT_CHAR_LIMIT,
        ledger_path: str | Path | None = None,
    ) -> None:
        # Legacy parameters are accepted for compatibility with callers, but
        # deliberately ignored. Platform spend limits are the enforcement layer.
        del max_requests_per_session, max_requests_per_day, max_session_usd, max_daily_usd
        if max_input_chars < 100:
            raise ValueError("max_input_chars must be at least 100.")
        self.max_input_chars = max_input_chars
        self.ledger_path = (
            Path(ledger_path).expanduser()
            if ledger_path else Path.home() / ".survive-somehow" / "openai_usage.json"
        )
        self._lock = threading.Lock()
        self._session_requests = 0
        self._session_estimated_usd = 0.0
        self._session_input_tokens = 0
        self._session_output_tokens = 0
        self._unknown_usage_requests = 0
        self._reservations: dict[str, UsageReservation] = {}
        self._ledger_usable = True

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).date().isoformat()

    def _load_ledger(self) -> dict[str, Any]:
        today = self._today()
        if not self._ledger_usable:
            return {"date_utc": today, "estimated_usd": 0.0, "requests": 0, "input_tokens": 0, "output_tokens": 0}
        if not self.ledger_path.exists():
            return {"date_utc": today, "estimated_usd": 0.0, "requests": 0, "input_tokens": 0, "output_tokens": 0}
        try:
            data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("ledger root must be an object")
            if data.get("date_utc") != today:
                return {"date_utc": today, "estimated_usd": 0.0, "requests": 0, "input_tokens": 0, "output_tokens": 0}
            return {
                "date_utc": today,
                "estimated_usd": max(0.0, float(data.get("estimated_usd", 0.0))),
                "requests": max(0, int(data.get("requests", 0))),
                "input_tokens": max(0, int(data.get("input_tokens", 0))),
                "output_tokens": max(0, int(data.get("output_tokens", 0))),
            }
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            self._ledger_usable = False
            warnings.warn(
                f"Could not read local OpenAI usage ledger at {self.ledger_path}; "
                "continuing without persisted accounting. No API request will be blocked.",
                RuntimeWarning,
                stacklevel=2,
            )
            return {"date_utc": today, "estimated_usd": 0.0, "requests": 0, "input_tokens": 0, "output_tokens": 0}

    def _save_ledger(self, data: dict[str, Any]) -> None:
        if not self._ledger_usable:
            return
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.ledger_path.with_suffix(self.ledger_path.suffix + ".tmp")
            temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(temporary, self.ledger_path)
        except OSError as exc:
            self._ledger_usable = False
            warnings.warn(
                f"Could not update local OpenAI usage ledger at {self.ledger_path}: {exc}. "
                "Gameplay will continue; usage is tracked in memory for this process.",
                RuntimeWarning,
                stacklevel=2,
            )

    @staticmethod
    def estimate_actual_cost(input_tokens: int, output_tokens: int) -> float:
        return (
            max(0, input_tokens) * INPUT_USD_PER_MILLION
            + max(0, output_tokens) * OUTPUT_USD_PER_MILLION
        ) / 1_000_000

    def reserve(
        self,
        *,
        input_chars: int,
        estimated_output_tokens: int | None = None,
    ) -> UsageReservation:
        if input_chars > self.max_input_chars:
            raise UsageGuardError(
                f"The prompt is too large ({input_chars:,} characters; limit {self.max_input_chars:,}). "
                "No API request was sent. The v1.0.9 combined system+user prompt ceiling is 22,000 characters."
            )
        estimated_input_tokens = math.ceil(max(0, input_chars) / 2)
        # This is an accounting estimate only. It does not reserve, cap or
        # constrain the number of output tokens returned by the API.
        estimated_output_tokens = (
            estimated_output_tokens
            if estimated_output_tokens and estimated_output_tokens > 0
            else UNKNOWN_OUTPUT_TOKEN_ESTIMATE
        )
        estimated_usd = self.estimate_actual_cost(estimated_input_tokens, estimated_output_tokens)
        reservation = UsageReservation(
            str(uuid.uuid4()), estimated_usd, estimated_input_tokens, estimated_output_tokens
        )
        with self._lock:
            ledger = self._load_ledger()
            ledger["estimated_usd"] += estimated_usd
            ledger["requests"] += 1
            ledger["input_tokens"] += estimated_input_tokens
            ledger["output_tokens"] += estimated_output_tokens
            self._save_ledger(ledger)
        self._session_requests += 1
        self._session_estimated_usd += estimated_usd
        self._session_input_tokens += estimated_input_tokens
        self._session_output_tokens += estimated_output_tokens
        self._reservations[reservation.reservation_id] = reservation
        return reservation

    def settle(
        self,
        reservation: UsageReservation,
        *,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> float:
        """Replace the conservative estimate with actual provider usage when available."""
        held = self._reservations.pop(reservation.reservation_id, None)
        if held is None:
            return 0.0
        usage_known = input_tokens is not None and output_tokens is not None
        if usage_known:
            actual_input = max(0, int(input_tokens or 0))
            actual_output = max(0, int(output_tokens or 0))
            actual_usd = self.estimate_actual_cost(actual_input, actual_output)
        else:
            actual_input = held.estimated_input_tokens
            actual_output = held.estimated_output_tokens
            actual_usd = held.estimated_usd
            self._unknown_usage_requests += 1

        delta_cost = actual_usd - held.estimated_usd
        delta_input = actual_input - held.estimated_input_tokens
        delta_output = actual_output - held.estimated_output_tokens
        with self._lock:
            ledger = self._load_ledger()
            ledger["estimated_usd"] = max(0.0, ledger["estimated_usd"] + delta_cost)
            ledger["input_tokens"] = max(0, ledger["input_tokens"] + delta_input)
            ledger["output_tokens"] = max(0, ledger["output_tokens"] + delta_output)
            self._save_ledger(ledger)
        self._session_estimated_usd = max(0.0, self._session_estimated_usd + delta_cost)
        self._session_input_tokens = max(0, self._session_input_tokens + delta_input)
        self._session_output_tokens = max(0, self._session_output_tokens + delta_output)
        return actual_usd

    @property
    def session_summary(self) -> dict[str, float | int | bool]:
        return {
            "requests": self._session_requests,
            "input_tokens": self._session_input_tokens,
            "output_tokens": self._session_output_tokens,
            "total_tokens": self._session_input_tokens + self._session_output_tokens,
            "estimated_usd": round(self._session_estimated_usd, 6),
            "unknown_usage_requests": self._unknown_usage_requests,
            "input_character_limit": self.max_input_chars,
            "local_request_or_spend_limits_enforced": False,
        }


def usage_guard_from_env() -> OpenAIUsageGuard:
    """Create accounting with the v1.0.9 22,000-character prompt ceiling.

    Older .env files may still contain request/USD caps and a 20,000-character
    setting. The former are ignored, and the prompt ceiling is intentionally
    fixed at the user's requested 22,000 characters for this release.
    """
    return OpenAIUsageGuard(
        max_input_chars=DEFAULT_INPUT_CHAR_LIMIT,
        ledger_path=os.getenv("OPENAI_USAGE_LEDGER_PATH") or None,
    )
