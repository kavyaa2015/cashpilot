"""Groq intent identification for the conversational financial analyst."""

from __future__ import annotations

import json
import os
import re
from typing import Any


THIN_SLICE_PROMPT = (
    "Return only a JSON object identifying this financial question. "
    "Use operation 'kpi', metric 'revenue', periods as "
    '[{"start":"YYYY-MM","end":"YYYY-MM"}], and as_of_date null. '
    "Recognize October 2026 or October as 2026-10."
)


def _local_thin_slice_intent(question: str) -> dict[str, Any]:
    text = question.lower()
    month_match = re.search(
        r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
        r"may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|"
        r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        r"(?:\s+20(24|25|26))?",
        text,
    )
    month_names = {
        "jan": "01",
        "feb": "02",
        "mar": "03",
        "apr": "04",
        "may": "05",
        "jun": "06",
        "jul": "07",
        "aug": "08",
        "sep": "09",
        "oct": "10",
        "nov": "11",
        "dec": "12",
    }
    if month_match and "revenue" in text:
        month_token = month_match.group(1)
        month_number = month_names[next(
            key for key in month_names if month_token.startswith(key)
        )]
        year = month_match.group(2)
        period = f"20{year}-{month_number}" if year else "2026-" + month_number
        return {
            "operation": "kpi",
            "metric": "revenue",
            "periods": [{"start": period, "end": period}],
            "as_of_date": None,
        }
    return {
        "operation": "unsupported",
        "metric": None,
        "periods": [],
        "as_of_date": None,
    }


def identify_thin_slice_intent(
    question: str,
    *,
    client: Any | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Use Groq to identify the thin-slice KPI intent."""
    if client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            return _local_thin_slice_intent(question)
        try:
            from groq import Groq

            client = Groq(api_key=api_key)
        except Exception:
            return _local_thin_slice_intent(question)

    selected_model = model or os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-20b",
    )
    try:
        response = client.chat.completions.create(
            model=selected_model,
            messages=[
                {"role": "system", "content": THIN_SLICE_PROMPT},
                {"role": "user", "content": question},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        intent = json.loads(content)
    except Exception:
        return _local_thin_slice_intent(question)

    operation = intent.get("operation")
    metric = intent.get("metric")
    periods = intent.get("periods")
    if operation != "kpi" or metric != "revenue":
        return _local_thin_slice_intent(question)
    if not isinstance(periods, list) or not periods:
        return _local_thin_slice_intent(question)

    return {
        "operation": "kpi",
        "metric": "revenue",
        "periods": periods,
        "as_of_date": intent.get("as_of_date"),
    }
