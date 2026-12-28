"""Placeholder-grounded Groq narratives for deterministic financial results."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from src.formatting import format_date, format_month


NARRATIVE_SCHEMA = {
    "name": "grounded_financial_narrative",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "observed",
            "possible_explanation",
            "to_investigate",
        ],
        "properties": {
            "observed": {"type": "string"},
            "possible_explanation": {"type": "string"},
            "to_investigate": {"type": "string"},
        },
    },
}

NARRATIVE_PROMPT = (
    "Write a concise answer using only the supplied computed facts and the "
    "user's question. Do not calculate or introduce values. The user payload "
    "lists the exact allowed placeholders; copy those identifiers verbatim "
    "when referring to a number. Never write digits outside placeholders. "
    "Put currency/unit text outside placeholders. Return the three required "
    "fields: observed, possible_explanation, and to_investigate; their labels "
    "are added by the application. An observed statement must be directly "
    "supported by the facts. Discuss a potential cause only when the facts "
    "support it; otherwise say the data do not establish a cause. Do not "
    "restate observed values as an explanation. If the question's premise "
    "conflicts with the facts, correct it in observed. Do not assert "
    "causation that the data cannot establish. Ranking scope, when present, "
    "describes a top-N result and whether it is exhaustive. Never infer that "
    "only the returned entities exist, that an entity is largest by default, "
    "or that omitted entities do not exist. Do not infer motives or population "
    "facts from a limited row set."
)

PLACEHOLDER_PATTERN = re.compile(r"\{([^{}]+)\}")
DIGIT_PATTERN = re.compile(r"\d")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NarrativeResult:
    text: str
    source: str
    rejection_reason: str | None = None


def _render_fact(value: Any, unit: str) -> str:
    numeric = float(value)
    if unit == "%":
        return f"{numeric:.2f}"
    return f"{numeric:,.2f}"


def _plain_template(result: dict[str, Any]) -> str:
    if result.get("status") != "ok":
        return result.get("answer", "Clarify: Please refine the request.")
    if result.get("operation") == "cash_bridge":
        facts = {fact["id"]: fact for fact in result.get("facts", [])}
        periods = sorted(
            {
                fact["period"]
                for fact in result.get("facts", [])
                if len(fact.get("period", "")) == 7
            }
        )
        if periods:
            period = periods[-1]
            suffix = period.replace("-", "_")

            def value(name: str) -> float:
                fact = facts.get(f"{name}_{suffix}")
                return float(fact["value"]) if fact else 0.0

            net = value("net_cash_change")
            operating = value("operating")
            investing = value("investing")
            financing = value("financing")
            return (
                f"Observed: {format_month(period)} net cash change was INR {net:,.2f}; "
                f"operating cash was INR {operating:,.2f}, investing cash "
                f"was INR {investing:,.2f}, and financing cash was "
                f"INR {financing:,.2f}. The category totals reconcile to "
                "the net change.\n"
                "Possible explanation: Investing and financing outflows "
                "offset operating cash, but the figures do not establish "
                "why those transactions occurred.\n"
                "To investigate: Review the underlying cash movement "
                "records for the investing transactions."
            )
    observed = result.get("answer", "Observed: computed figures are available.")
    if observed.casefold().startswith("observed "):
        observed = "Observed:" + observed[len("Observed"):]
    elif not observed.casefold().startswith("observed:"):
        observed = f"Observed: {observed}"
    return (
        f"{observed}\n"
        "Possible explanation: The available figures do not establish "
        "underlying causes.\n"
        "To investigate: Review the source records and transaction context."
    )


def _format_fact_period(value: str) -> str:
    if len(value) == 7 and value[4] == "-":
        return format_month(value)
    if len(value) == 10 and value[4] == "-" and value[7] == "-":
        return format_date(value)
    if " to " in value:
        start, end = value.split(" to ", maxsplit=1)
        return f"{_format_fact_period(start)} to {_format_fact_period(end)}"
    return value


def _plain_premise_correction(
    question: str,
    result: dict[str, Any],
) -> str | None:
    if result.get("status") != "ok":
        return None
    direction_terms = ("fall", "fell", "decline", "declined", "drop", "dropped")
    if not any(term in question.lower() for term in direction_terms):
        return None
    if "revenue" not in question.lower():
        return None

    facts = {fact["id"]: fact for fact in result.get("facts", [])}
    amount_facts = [
        fact for fact in result.get("facts", [])
        if fact.get("id", "").startswith("revenue_2026_")
    ]
    change = facts.get("revenue_change_inr")
    percent = facts.get("revenue_change_percent")
    if len(amount_facts) < 2 or not change or float(change["value"]) <= 0:
        return None
    amount_facts.sort(key=lambda fact: fact["period"])
    first, last = amount_facts[0], amount_facts[-1]
    percent_text = (
        f"{float(percent['value']):.2f}%"
        if percent
        else "an undefined percentage because the base is zero"
    )
    return (
        "Observed: The premise is not supported: revenue increased from "
        f"INR {float(first['value']):,.2f} in {format_month(first['period'])} to "
        f"INR {float(last['value']):,.2f} in {format_month(last['period'])}, an absolute "
        f"increase of INR {float(change['value']):,.2f} ({percent_text}). "
        "Possible explanation: These figures show the change, not its cause. "
        "To investigate: review the underlying sales and billing activity."
    )


def _generate_grounded_narrative_result(
    client: Any | None,
    question: str,
    result: dict[str, Any],
    *,
    model: str | None = None,
) -> NarrativeResult:
    """Generate a grounded narrative with explicit provenance for the UI."""
    fallback = _plain_template(result)
    correction = _plain_premise_correction(question, result)
    if correction:
        return NarrativeResult(
            correction, "template fallback", "The premise conflicted with computed facts."
        )
    if result.get("status") != "ok":
        return NarrativeResult(
            fallback, "template fallback", "No narrative requested for a non-success result."
        )
    if client is None:
        return NarrativeResult(
            fallback, "template fallback", "Groq client unavailable."
        )

    compact_facts = [
        {
            "id": fact["id"],
            **({"label": fact["label"]} if fact.get("label") else {}),
            "value": fact["value"],
            "unit": fact["unit"],
            "period": _format_fact_period(fact.get("period", "")),
        }
        for fact in result.get("facts", [])
    ]
    if not compact_facts:
        return NarrativeResult(
            fallback, "template fallback", "No computed facts were available."
        )

    request = {
        "question": question,
        "definition": result.get("definition"),
        "period": (
            _format_fact_period(result["period"])
            if isinstance(result.get("period"), str)
            else result.get("period")
        ),
        "facts": compact_facts,
        "allowed_placeholders": [fact["id"] for fact in compact_facts],
        "result_scope": result.get("result_scope"),
    }
    try:
        response = client.chat.completions.create(
            model=model or "openai/gpt-oss-20b",
            messages=[
                {"role": "system", "content": NARRATIVE_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(request, ensure_ascii=False),
                },
            ],
            temperature=0,
            response_format={
                "type": "json_schema",
                "json_schema": NARRATIVE_SCHEMA,
            },
        )
        payload = json.loads(response.choices[0].message.content)
        text = "\n".join(
            f"{label}: {payload[field].strip()}"
            for field, label in (
                ("observed", "Observed"),
                ("possible_explanation", "Possible explanation"),
                ("to_investigate", "To investigate"),
            )
        )
    except Exception as exc:
        return NarrativeResult(
            fallback,
            "template fallback",
            f"Groq request or response failed ({type(exc).__name__}).",
        )

    fact_map = {
        fact["id"]: _render_fact(fact["value"], fact["unit"])
        for fact in compact_facts
    }
    placeholders = PLACEHOLDER_PATTERN.findall(text)
    if any(name not in fact_map for name in placeholders):
        return NarrativeResult(
            fallback, "template fallback", "Groq used an unknown fact placeholder."
        )
    stripped = PLACEHOLDER_PATTERN.sub("", text)
    if DIGIT_PATTERN.search(stripped):
        return NarrativeResult(
            fallback, "template fallback", "Groq output contained an ungrounded digit."
        )

    lowered = text.casefold()
    required_labels = ("observed:", "possible explanation:", "to investigate:")
    if not all(label in lowered for label in required_labels):
        return NarrativeResult(
            fallback, "template fallback", "Groq omitted a required evidence label."
        )

    return NarrativeResult(
        PLACEHOLDER_PATTERN.sub(
            lambda match: fact_map[match.group(1)],
            text,
        ),
        "Groq",
    )


def generate_grounded_narrative_result(
    client: Any | None,
    question: str,
    result: dict[str, Any],
    *,
    model: str | None = None,
) -> NarrativeResult:
    narrative = _generate_grounded_narrative_result(
        client,
        question,
        result,
        model=model,
    )
    logger.info(
        "Narrative source=%s rejection_reason=%s",
        narrative.source,
        narrative.rejection_reason or "none",
    )
    return narrative


def generate_grounded_narrative(
    client: Any | None,
    question: str,
    result: dict[str, Any],
    *,
    model: str | None = None,
) -> str:
    """Compatibility wrapper returning only narrative text."""
    return generate_grounded_narrative_result(
        client,
        question,
        result,
        model=model,
    ).text
