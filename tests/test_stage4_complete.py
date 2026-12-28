from pathlib import Path

import pytest

from src.analyst import answer_contract_intent
from src.intents import IntentContract, validate_intent_result


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def contract_json(**overrides):
    data = {
        "status": "ok",
        "operation": "kpi",
        "metric": "revenue",
        "periods": [{"start": "2026-10", "end": "2026-10"}],
        "as_of_date": None,
        "filters": {"region": None, "customer_id": None, "cost_type": None},
        "group_by": None,
        "limit": 20,
        "clarification": None,
    }
    data.update(overrides)
    return data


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
    def __init__(self, *responses):
        self.responses = list(responses)
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return _Response(response)


def test_ai_authentication_error_is_service_unavailable():
    class AuthenticationError(Exception):
        pass

    result = validate_intent_result(
        _MockClient(AuthenticationError("bad key")),
        "What was October revenue?",
    )
    assert result.source == "ai_unavailable"
    assert "AI service unavailable" in result.message


def test_ai_timeout_is_service_unavailable():
    class APITimeoutError(Exception):
        pass

    result = validate_intent_result(
        _MockClient(APITimeoutError("timeout")),
        "What was October revenue?",
    )
    assert result.source == "ai_unavailable"
    assert "AI service unavailable" in result.message


def test_ai_rate_limit_is_service_unavailable():
    class RateLimitError(Exception):
        pass

    result = validate_intent_result(
        _MockClient(RateLimitError("rate limit")),
        "What was October revenue?",
    )
    assert result.source == "ai_unavailable"
    assert "AI service unavailable" in result.message


@pytest.mark.parametrize(
    ("operation", "metric"),
    [
        ("kpi", "revenue"),
        ("trend", "revenue"),
        ("compare", "revenue"),
        ("rank", "outstanding"),
        ("breakdown", "outstanding"),
        ("aging", "outstanding"),
        ("cash_bridge", "net_cash_change"),
        ("summary", "revenue"),
    ],
)
def test_every_operation_routes_to_answer(operation, metric):
    if operation == "rank":
        intent = IntentContract.model_validate(
            contract_json(
                operation=operation,
                metric=metric,
                periods=[],
                as_of_date="2026-10-31",
                group_by="customer",
                limit=3,
            )
        )
    elif operation in {"breakdown", "aging"}:
        intent = IntentContract.model_validate(
            contract_json(
                operation=operation,
                metric=metric,
                periods=[],
                as_of_date="2026-10-31",
                group_by="region",
                limit=20,
            )
        )
    elif operation == "cash_bridge":
        intent = IntentContract.model_validate(
            contract_json(
                operation=operation,
                metric=metric,
                periods=[
                    {"start": "2026-09", "end": "2026-09"},
                    {"start": "2026-10", "end": "2026-10"},
                ],
            )
        )
    elif operation == "compare":
        intent = IntentContract.model_validate(
            contract_json(
                operation=operation,
                metric=metric,
                periods=[
                    {"start": "2026-09", "end": "2026-09"},
                    {"start": "2026-10", "end": "2026-10"},
                ],
            )
        )
    elif operation == "trend":
        intent = IntentContract.model_validate(
            contract_json(
                operation=operation,
                metric=metric,
                periods=[
                    {"start": "2026-08", "end": "2026-10"},
                ],
            )
        )
    else:
        intent = IntentContract.model_validate(
            contract_json(operation=operation, metric=metric)
        )

    answer = answer_contract_intent(DATA_DIR, "", intent)
    assert answer["status"] == "ok"
    assert answer["facts"]
    assert answer["table"] is not None
    assert answer["definition"]
    assert answer["source_files"]
    assert answer["filters"] is not None


def test_unsupported_region_cash_combination_never_changes_answer():
    intent = IntentContract.model_validate(
        contract_json(
            operation="cash_bridge",
            metric="net_cash_change",
            periods=[
                {"start": "2026-09", "end": "2026-09"},
                {"start": "2026-10", "end": "2026-10"},
            ],
            filters={
                "region": "East",
                "customer_id": None,
                "cost_type": None,
            },
        )
    )
    answer = answer_contract_intent(DATA_DIR, "", intent)
    assert answer["status"] == "unsupported"


def test_october_revenue_golden_end_to_end():
    intent = IntentContract.model_validate(
        contract_json(
            operation="kpi",
            metric="revenue",
        )
    )
    answer = answer_contract_intent(DATA_DIR, "", intent)
    fact = next(f for f in answer["facts"] if f["id"] == "revenue_2026_10")
    assert fact["value"] == pytest.approx(5250080.05, abs=0.01)


def test_october_cash_bridge_golden_end_to_end():
    intent = IntentContract.model_validate(
        contract_json(
            operation="cash_bridge",
            metric="net_cash_change",
            periods=[
                {"start": "2026-09", "end": "2026-09"},
                {"start": "2026-10", "end": "2026-10"},
            ],
        )
    )
    answer = answer_contract_intent(DATA_DIR, "", intent)
    values = {fact["id"]: fact["value"] for fact in answer["facts"]}
    assert values["net_cash_change_2026_10"] == pytest.approx(
        -1156971.16, abs=0.01
    )
    assert values["closing_cash_2026_10"] == pytest.approx(
        4692519.01, abs=0.01
    )


def test_trend_expands_contiguous_month_intents_to_all_requested_rows():
    intent = IntentContract.model_validate(
        contract_json(
            operation="trend",
            metric="revenue",
            periods=[
                {"start": "2026-10", "end": "2026-10"},
                {"start": "2026-08", "end": "2026-08"},
                {"start": "2026-09", "end": "2026-09"},
            ],
        )
    )

    answer = answer_contract_intent(DATA_DIR, "", intent)

    assert [row["month"] for row in answer["table"]] == [
        "2026-08",
        "2026-09",
        "2026-10",
    ]
    assert [fact["id"] for fact in answer["facts"]] == [
        "revenue_2026_08",
        "revenue_2026_09",
        "revenue_2026_10",
    ]


def test_cash_bridge_orders_periods_without_changing_component_signs():
    intent = IntentContract.model_validate(
        contract_json(
            operation="cash_bridge",
            metric=None,
            periods=[
                {"start": "2026-10", "end": "2026-10"},
                {"start": "2026-09", "end": "2026-09"},
            ],
        )
    )

    answer = answer_contract_intent(DATA_DIR, "", intent)
    values = {fact["id"]: fact["value"] for fact in answer["facts"]}

    assert [row["month"] for row in answer["table"]] == [
        "2026-09",
        "2026-10",
    ]
    assert values["operating_2026_10"] == pytest.approx(3443028.84)
    assert values["investing_2026_10"] == pytest.approx(-3900000.00)
    assert values["financing_2026_10"] == pytest.approx(-700000.00)
    assert values["net_cash_change_2026_10"] == pytest.approx(-1156971.16)


def test_balance_answers_state_the_effective_snapshot_date():
    payable_intent = IntentContract.model_validate(
        contract_json(
            metric="payables",
            periods=[],
            as_of_date=None,
        )
    )
    overdue_rank_intent = IntentContract.model_validate(
        contract_json(
            operation="rank",
            metric="overdue",
            periods=[],
            group_by="customer",
            as_of_date=None,
        )
    )
    overdue_breakdown_intent = IntentContract.model_validate(
        contract_json(
            operation="breakdown",
            metric="overdue",
            periods=[],
            group_by="region",
            as_of_date=None,
        )
    )

    results = [
        answer_contract_intent(DATA_DIR, "", intent)
        for intent in (
            payable_intent,
            overdue_rank_intent,
            overdue_breakdown_intent,
        )
    ]

    assert all(
        "October 31, 2026" in result["answer"] for result in results
    )
    payables = next(
        fact for fact in results[0]["facts"]
        if fact["id"] == "payables_2026_10_31"
    )
    assert payables["value"] == pytest.approx(1212472.84, abs=0.01)
    assert "INR 1,212,472.84" in results[0]["answer"]
    assert "INR 1,637,338.19" in results[2]["answer"]


def test_closing_cash_answer_names_month_end_date():
    intent = IntentContract.model_validate(
        contract_json(
            metric="closing_cash",
            periods=[{"start": "2026-10", "end": "2026-10"}],
        )
    )

    answer = answer_contract_intent(DATA_DIR, "", intent)

    assert "closing cash" in answer["answer"]
    assert "October 31, 2026" in answer["answer"]
    assert "INR 4,692,519.01" in answer["answer"]
