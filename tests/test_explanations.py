import json
from pathlib import Path

from src.analyst import answer_contract_intent
from src.explanations import (
    NARRATIVE_SCHEMA,
    generate_grounded_narrative,
    generate_grounded_narrative_result,
)
from src.intents import IntentContract


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class _Message:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Message(content)


class _Response:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class _MockClient:
    def __init__(self, content=None, error=None):
        self.content = content
        self.error = error
        self.chat = self
        self.completions = self
        self.request = None

    def create(self, **kwargs):
        self.request = kwargs
        if self.error:
            raise self.error
        return _Response(self.content)


def _narrative_payload(
    observed,
    possible_explanation="The available facts do not establish a cause.",
    to_investigate="Review the source records for additional context.",
):
    return json.dumps(
        {
            "observed": observed,
            "possible_explanation": possible_explanation,
            "to_investigate": to_investigate,
        }
    )


def _intent(operation, metric, periods):
    return IntentContract.model_validate(
        {
            "status": "ok",
            "operation": operation,
            "metric": metric,
            "periods": [
                {"start": start, "end": end}
                for start, end in periods
            ],
            "as_of_date": None,
            "filters": {
                "region": None,
                "customer_id": None,
                "cost_type": None,
            },
            "group_by": None,
            "limit": 20,
            "clarification": None,
        }
    )


def _compare_result():
    intent = _intent(
        "compare",
        "revenue",
        [("2026-10", "2026-10"), ("2026-09", "2026-09")],
    )
    return answer_contract_intent(DATA_DIR, "Compare revenue", intent)


def test_invented_digit_falls_back_to_plain_template():
    result = _compare_result()
    client = _MockClient(
        _narrative_payload(
            "revenue was {revenue_2026_09}, and the other amount is 999."
        )
    )

    answer = generate_grounded_narrative(
        client,
        "Compare September and October revenue",
        result,
    )

    assert "Possible explanation:" in answer
    assert "To investigate:" in answer
    assert "999" not in answer


def test_unknown_placeholder_falls_back_to_plain_template():
    result = _compare_result()
    client = _MockClient(
        _narrative_payload("{made_up_fact}")
    )

    answer = generate_grounded_narrative(client, "Compare revenue", result)

    assert "Possible explanation:" in answer
    assert "To investigate:" in answer
    assert "made_up_fact" not in answer


def test_valid_placeholders_are_filled_from_facts():
    result = _compare_result()
    client = _MockClient(
        _narrative_payload(
            "revenue moved from {revenue_2026_09} to {revenue_2026_10}, "
            "a change of {revenue_change_percent}%."
        )
    )

    answer = generate_grounded_narrative(client, "Compare revenue", result)

    assert "4,988,908.45" in answer
    assert "5,250,080.05" in answer
    assert "%" in answer
    assert "Observed:" in answer
    assert "Possible explanation:" in answer
    assert "To investigate:" in answer


def test_narrative_schema_requires_each_labeled_section():
    required = NARRATIVE_SCHEMA["schema"]["required"]

    assert required == [
        "observed",
        "possible_explanation",
        "to_investigate",
    ]


def test_groq_failure_returns_figures_from_plain_template():
    result = _compare_result()
    answer = generate_grounded_narrative(
        _MockClient(error=TimeoutError("timeout")),
        "Compare revenue",
        result,
    )

    assert "Possible explanation:" in answer
    assert "To investigate:" in answer
    assert "4,988,908.45" in answer
    assert "5,250,080.05" in answer


def test_bad_request_failure_returns_figures_and_records_reason():
    class BadRequestError(Exception):
        pass

    result = _compare_result()
    narrative = generate_grounded_narrative_result(
        _MockClient(error=BadRequestError("invalid request")),
        "Compare revenue",
        result,
    )

    assert "4,988,908.45" in narrative.text
    assert "5,250,080.05" in narrative.text
    assert narrative.source == "template fallback"
    assert "BadRequestError" in narrative.rejection_reason


def test_groq_receives_only_question_and_computed_facts():
    result = _compare_result()
    client = _MockClient(_narrative_payload("{revenue_2026_09}."))

    generate_grounded_narrative(client, "Compare revenue", result)

    sent = json.dumps(client.request["messages"])
    assert "invoices.csv" not in sent
    assert "table" not in sent
    assert "facts" in sent


def test_revenue_decline_premise_corrected_by_computed_values():
    result = _compare_result()
    client = _MockClient(
        _narrative_payload(
            "revenue increased by {revenue_change_percent}%."
        )
    )
    answer = generate_grounded_narrative(
        client,
        "Why did revenue fall in October?",
        result,
    )
    assert "increased" in answer
    assert "fell" not in answer.lower()


def test_cash_bridge_allows_null_metric_and_returns_facts():
    intent = _intent(
        "cash_bridge",
        None,
        [("2026-09", "2026-09"), ("2026-10", "2026-10")],
    )
    result = answer_contract_intent(DATA_DIR, "Why did cash fall?", intent)

    assert result["status"] == "ok"
    assert result["facts"]
    assert result["definition"]


def test_cash_bridge_fallback_shows_reconciliation_without_claiming_cause():
    intent = _intent(
        "cash_bridge",
        None,
        [("2026-09", "2026-09"), ("2026-10", "2026-10")],
    )
    result = answer_contract_intent(DATA_DIR, "Why did cash fall?", intent)
    answer = generate_grounded_narrative(
        _MockClient(error=TimeoutError("timeout")),
        "Why did cash fall in October?",
        result,
    )

    assert "3,443,028.84" in answer
    assert "3,900,000.00" in answer
    assert "do not establish why" in answer
    assert "Possible explanation:" in answer
    assert "To investigate:" in answer


def test_rank_narrative_receives_limit_and_non_exhaustive_scope():
    intent = IntentContract.model_validate(
        {
            "status": "ok",
            "operation": "rank",
            "metric": "overdue",
            "periods": [],
            "as_of_date": "2026-10-31",
            "filters": {
                "region": None,
                "customer_id": None,
                "cost_type": None,
            },
            "group_by": "customer",
            "limit": 1,
            "clarification": None,
        }
    )
    result = answer_contract_intent(DATA_DIR, "Who owes us the most?", intent)
    client = _MockClient(
        _narrative_payload(
            "the top row is {silveroak_properties}."
        )
    )

    generate_grounded_narrative(client, "Who owes us the most?", result)

    request = json.loads(client.request["messages"][1]["content"])
    assert request["result_scope"]["rows_returned"] == 1
    assert request["result_scope"]["row_limit"] == 1
    assert request["result_scope"]["ranking_is_exhaustive"] is False
    assert request["facts"][0]["label"] == "SilverOak Properties"


def test_non_success_result_is_not_wrapped_as_a_narrative():
    intent = IntentContract.model_validate(
        {
            "status": "clarify",
            "operation": "kpi",
            "metric": None,
            "periods": [],
            "as_of_date": None,
            "filters": {
                "region": None,
                "customer_id": None,
                "cost_type": None,
            },
            "group_by": None,
            "limit": 20,
            "clarification": "Which reporting month should I use?",
        }
    )
    result = answer_contract_intent(DATA_DIR, "How are we doing?", intent)

    narrative = generate_grounded_narrative(
        None,
        "How are we doing?",
        result,
    )

    assert narrative == "Clarify: Which reporting month should I use?"
    assert "Possible explanation:" not in narrative
