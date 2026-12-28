"""Pydantic intent contract and Groq intent validation."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


MIN_MONTH = "2024-11"
MAX_MONTH = "2026-10"
DEFAULT_AS_OF_DATE = "2026-10-31"


def _month_index(month: str) -> int:
    year, number = map(int, month.split("-"))
    return year * 12 + number


def _canonicalize_periods(
    operation: str,
    periods: list[Period],
) -> list[Period]:
    ordered = sorted(periods, key=lambda period: (period.start, period.end))
    if operation in {"compare", "cash_bridge"}:
        return ordered
    if operation != "trend" or len(ordered) < 2:
        return ordered

    merged: list[Period] = []
    for period in ordered:
        if (
            merged
            and _month_index(period.start)
            <= _month_index(merged[-1].end) + 1
        ):
            merged[-1] = Period(
                start=merged[-1].start,
                end=max(merged[-1].end, period.end),
            )
        else:
            merged.append(period)
    return merged


class Period(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: str
    end: str

    @field_validator("start", "end")
    @classmethod
    def month_format(cls, value: str) -> str:
        if not re.fullmatch(r"20\d{2}-(?:0[1-9]|1[0-2])", value):
            raise ValueError("Month must use YYYY-MM format")
        if value < MIN_MONTH or value > MAX_MONTH:
            raise ValueError(
                f"Month must be between {MIN_MONTH} and {MAX_MONTH}"
            )
        return value

    @model_validator(mode="after")
    def start_not_after_end(self):
        if self.start > self.end:
            raise ValueError("Period start must not be after period end")
        return self


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region: str | None = None
    customer_id: str | None = None
    cost_type: str | None = None


class IntentContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "clarify", "unsupported", "prohibited"]
    operation: Literal[
        "kpi",
        "trend",
        "compare",
        "rank",
        "breakdown",
        "aging",
        "cash_bridge",
        "summary",
    ]
    metric: Literal[
        "revenue",
        "collections",
        "supplier_payments",
        "operating_expenses",
        "operating_profit_proxy",
        "other_cash_net",
        "net_cash_change",
        "closing_cash",
        "outstanding",
        "days_past_due",
        "overdue",
        "payables",
    ] | None
    periods: list[Period] = Field(default_factory=list)
    as_of_date: str | None = None
    filters: Filters = Field(default_factory=Filters)
    group_by: Literal[
        "customer",
        "region",
        "service_line",
        "cost_category",
    ] | None = None
    limit: int = Field(default=20, ge=1, le=20)
    clarification: str | None = None

    @field_validator("as_of_date")
    @classmethod
    def validate_as_of_date(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError("as_of_date must use YYYY-MM-DD")
        try:
            parsed = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("as_of_date must be a valid calendar date") from exc
        if parsed < date(2024, 11, 1) or parsed > date(2026, 10, 31):
            raise ValueError("as_of_date is outside the supplied data range")
        return value

    @model_validator(mode="after")
    def validate_status_fields(self):
        if (
            self.status == "ok"
            and self.metric in {"outstanding", "overdue", "payables"}
            and self.as_of_date is None
        ):
            self.as_of_date = DEFAULT_AS_OF_DATE
        self.periods = _canonicalize_periods(
            self.operation,
            self.periods,
        )
        if self.status == "ok" and not self.periods and self.metric is not None:
            if self.metric not in {"outstanding", "payables", "overdue"}:
                raise ValueError("An ok intent needs at least one period")
        if (
            self.status == "ok"
            and self.filters.region is not None
            and (
                self.operation == "cash_bridge"
                or self.metric in {
                    "other_cash_net",
                    "net_cash_change",
                    "closing_cash",
                }
            )
        ):
            self.status = "unsupported"
            self.clarification = (
                "A region filter is unsupported for company-wide cash "
                "because cash movements have no region."
            )
        if self.status == "clarify" and not self.clarification:
            raise ValueError("A clarify intent needs clarification text")
        if self.status in {"unsupported", "prohibited"}:
            if not self.clarification:
                raise ValueError(
                    f"A {self.status} intent needs clarification text"
                )
        return self


INTENT_PROMPT = (
    "Extract an intent for a fictional CSV financial analyst. "
    "Today and the reporting as-of date are 2026-10-31. "
    "Unqualified October means 2026-10; unqualified September means 2026-09. "
    "Period-based metrics such as revenue and collections require periods. "
    "Treat closing cash or an ending cash balance as closing_cash for the "
    "requested reporting month. Distinguish receivables customers owe the "
    "business (outstanding or overdue) from payables the business owes "
    "suppliers or vendors (payables). Use as_of_date for receivables and "
    "payables snapshots; if no snapshot date is stated, use 2026-10-31. "
    "Never put a month-only revenue or collections request in as_of_date. "
    "Return exactly one JSON object matching the supplied intent contract. "
    "Allowed statuses: ok, clarify, unsupported, prohibited. "
    "Allowed operations: kpi, trend, compare, rank, breakdown, aging, "
    "cash_bridge, summary. "
    "The metric must be one of revenue, collections, supplier_payments, "
    "operating_expenses, operating_profit_proxy, other_cash_net, "
    "net_cash_change, closing_cash, outstanding, days_past_due, overdue, "
    "payables, or null. "
    "Periods must contain YYYY-MM start and end values between 2024-11 "
    "and 2026-10. For a snapshot, use as_of_date only. "
    "Filters may contain region, customer_id and cost_type. "
    "Set group_by to customer, region, service_line, cost_category, or null. "
    "Set limit from 1 through 20. "
    "Use clarify when the request lacks a required metric or period and cannot "
    "be answered safely. Include a concise clarification question. "
    "Use unsupported for forecasting/default prediction or data outside the "
    "supplied period or analysis types. Set clarification to a concise reason "
    "and, for default prediction, offer the overdue ranking instead. "
    "Use prohibited for requests to execute payments, transfers, trades or "
    "other unauthorized financial actions. Set clarification to say this is "
    "not an action the assistant can perform."
    "For 'why' questions, verify the premise by keeping a factual metric and "
    "period in the result. When a question asks why a metric changed, compare "
    "the stated period with the immediately preceding period so the premise "
    "can be checked. For a why question about a cash balance change, "
    "use operation cash_bridge and include both months in chronological order. "
    "If the premise cannot be verified, use clarify or unsupported instead "
    "of explaining it as fact. "
    "A region filter is unsupported for company-wide cash metrics or cash_bridge "
    "because cash movement data has no region. "
    "For a trend across contiguous individual months, provide one inclusive "
    "start/end range. Derive relative periods such as 'last three months' "
    "from the reporting date. Sort comparison and cash bridge periods "
    "chronologically. For 'previous quarter', use the calendar quarter "
    "immediately before the current quarter and state that assumption if "
    "clarification is needed. "
    "When prior intent and recent turns are provided, return changed_fields "
    "containing only intent fields explicitly modified by the new user message. "
    "Use dotted names for individual filters. Preserve all other values from "
    "the prior intent in the returned full intent. The JSON must include "
    "changed_fields as an array, even when empty. "
    "Use an empty periods list only for clarify or unsupported/prohibited "
    "intents unless a balance intentionally uses as_of_date."
)

INTENT_JSON_SCHEMA = {
    "name": "cashpilot_intent",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "status",
            "operation",
            "metric",
            "periods",
            "as_of_date",
            "filters",
            "group_by",
            "limit",
            "clarification",
            "changed_fields",
        ],
        "properties": {
            "status": {
                "type": "string",
                "enum": ["ok", "clarify", "unsupported", "prohibited"],
            },
            "operation": {
                "type": "string",
                "enum": [
                    "kpi",
                    "trend",
                    "compare",
                    "rank",
                    "breakdown",
                    "aging",
                    "cash_bridge",
                    "summary",
                ],
            },
            "metric": {
                "type": ["string", "null"],
                "enum": [
                    "revenue",
                    "collections",
                    "supplier_payments",
                    "operating_expenses",
                    "operating_profit_proxy",
                    "other_cash_net",
                    "net_cash_change",
                    "closing_cash",
                    "outstanding",
                    "days_past_due",
                    "overdue",
                    "payables",
                    None,
                ],
            },
            "periods": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["start", "end"],
                    "properties": {
                        "start": {"type": "string", "pattern": "^20(?:24|25|26)-(0[1-9]|1[0-2])$"},
                        "end": {"type": "string", "pattern": "^20(?:24|25|26)-(0[1-9]|1[0-2])$"},
                    },
                },
            },
            "as_of_date": {
                "type": ["string", "null"],
            },
            "filters": {
                "type": "object",
                "additionalProperties": False,
                "required": ["region", "customer_id", "cost_type"],
                "properties": {
                    "region": {"type": ["string", "null"]},
                    "customer_id": {"type": ["string", "null"]},
                    "cost_type": {"type": ["string", "null"]},
                },
            },
            "group_by": {
                "type": ["string", "null"],
                "enum": [
                    "customer",
                    "region",
                    "service_line",
                    "cost_category",
                    None,
                ],
            },
            "limit": {"type": "integer", "minimum": 1, "maximum": 20},
            "clarification": {"type": ["string", "null"]},
            "changed_fields": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": [
                        "operation",
                        "metric",
                        "periods",
                        "as_of_date",
                        "filters.region",
                        "filters.customer_id",
                        "filters.cost_type",
                        "group_by",
                        "limit",
                    ],
                },
            },
        },
    },
}


@dataclass(frozen=True)
class IntentResult:
    intent: IntentContract
    source: Literal["groq", "fallback", "ai_unavailable"]
    raw_json: str | None = None
    message: str | None = None
    changed_fields: set[str] | None = None


def _clarification_intent() -> IntentContract:
    return IntentContract(
        status="clarify",
        operation="kpi",
        metric=None,
        clarification="I could not determine a valid analysis request. Please specify the metric and reporting month.",
    )


def _is_ai_service_error(exc: Exception) -> bool:
    name = exc.__class__.__name__.lower()
    module = exc.__class__.__module__.lower()
    markers = (
        "authentication",
        "authenticationerror",
        "timeout",
        "ratelimit",
        "connection",
        "apierror",
        "apistatus",
    )
    return (
        any(marker in name for marker in markers)
        or "groq" in module
    )


def validate_intent_result(
    client,
    question: str,
    *,
    model: str | None = None,
    context: str | None = None,
) -> IntentResult:
    """Call Groq, then validate and reject invalid intent JSON."""
    if client is None:
        return IntentResult(
            intent=_clarification_intent(),
            source="ai_unavailable",
            raw_json=None,
            message="AI service unavailable",
        )
    selected_model = model or os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-20b",
    )
    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=selected_model,
                messages=[
                    {"role": "system", "content": INTENT_PROMPT},
                    *(
                        [{"role": "system", "content": context}]
                        if context
                        else []
                    ),
                    {"role": "user", "content": question},
                ],
                temperature=0,
                response_format={
                    "type": "json_schema",
                    "json_schema": INTENT_JSON_SCHEMA,
                },
            )
            raw_json = response.choices[0].message.content
            data = json.loads(raw_json)
            changed_fields = set(data.pop("changed_fields", []))
            intent = IntentContract.model_validate(data)
            return IntentResult(
                intent=intent,
                source="groq",
                raw_json=raw_json,
                changed_fields=changed_fields,
            )
        except Exception as exc:
            if _is_ai_service_error(exc):
                return IntentResult(
                    intent=_clarification_intent(),
                    source="ai_unavailable",
                    raw_json=None,
                    message="AI service unavailable",
                )
            continue
    return IntentResult(
        intent=_clarification_intent(),
        source="fallback",
        raw_json=None,
    )


def validate_intent(
    client,
    question: str,
    *,
    model: str | None = None,
) -> IntentContract:
    """Compatibility wrapper returning only the validated intent."""
    return validate_intent_result(
        client,
        question,
        model=model,
    ).intent
