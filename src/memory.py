"""Short-lived, per-session conversational intent memory."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

from src.intents import (
    IntentContract,
    IntentResult,
    validate_intent_result,
)


@dataclass
class SessionMemory:
    """Keep the most recent three turns and latest successful intent."""

    turns: list[dict[str, str]] = field(default_factory=list)
    last_valid_intent: IntentContract | None = None

    def record(
        self,
        user_message: str,
        assistant_message: str,
        intent: IntentContract | None,
    ) -> None:
        self.turns.append(
            {
                "user": user_message,
                "assistant": assistant_message,
            }
        )
        self.turns = self.turns[-3:]
        if intent is not None and intent.status == "ok":
            self.last_valid_intent = intent.model_copy(deep=True)

    def reset(self) -> None:
        self.turns.clear()
        self.last_valid_intent = None


def _merge_mentioned_fields(
    previous: IntentContract,
    candidate: IntentContract,
    changed_fields: set[str],
) -> IntentContract:
    merged = previous.model_dump(mode="python")
    candidate_values = candidate.model_dump(mode="python")

    for field_name in (
        "operation",
        "metric",
        "periods",
        "as_of_date",
        "group_by",
        "limit",
    ):
        if field_name in changed_fields:
            merged[field_name] = candidate_values[field_name]

    for filter_field in ("region", "customer_id", "cost_type"):
        if f"filters.{filter_field}" in changed_fields:
            merged["filters"][filter_field] = candidate_values["filters"][
                filter_field
            ]

    merged["status"] = candidate.status
    merged["clarification"] = candidate.clarification
    return IntentContract.model_validate(merged)


def resolve_followup_intent(
    client: Any,
    question: str,
    memory: SessionMemory,
    *,
    model: str | None = None,
) -> IntentResult:
    """Resolve a question using recent turns and merge only explicit updates."""
    context = {
        "previous_valid_intent": (
            memory.last_valid_intent.model_dump(mode="json")
            if memory.last_valid_intent
            else None
        ),
        "recent_turns": memory.turns[-3:],
    }
    context_message = (
        "Conversation memory for resolving this question. "
        "The user is asking a follow-up to this context. "
        "If there is no previous valid intent, ask for clarification instead "
        "of inventing missing context. Return the complete updated intent and "
        "changed_fields containing only fields directly mentioned by this "
        "message. Preserve all other prior intent values.\n"
        + json.dumps(context, ensure_ascii=False)
    )
    result = validate_intent_result(
        client,
        question,
        model=model,
        context=context_message,
    )

    if result.source != "groq" or result.intent.status != "ok":
        return result
    if memory.last_valid_intent is None:
        return result

    changed_fields = result.changed_fields or set()
    merged = _merge_mentioned_fields(
        memory.last_valid_intent,
        result.intent,
        changed_fields,
    )
    return IntentResult(
        intent=merged,
        source=result.source,
        raw_json=result.raw_json,
        message=result.message,
        changed_fields=changed_fields,
    )
