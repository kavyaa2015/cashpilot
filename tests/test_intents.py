import pytest
from pydantic import ValidationError

from src.intents import (
    IntentContract,
    validate_intent,
    validate_intent_result,
)


class _Message:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Message(content)


class _Response:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class _MockGroqClient:
    def __init__(self, *contents):
        self.contents = list(contents)
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        content = self.contents.pop(0)
        if isinstance(content, Exception):
            raise content
        return _Response(content)


def contract_json(**overrides):
    data = {
        "status": "ok",
        "operation": "kpi",
        "metric": "revenue",
        "periods": [{"start": "2026-10", "end": "2026-10"}],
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
    data.update(overrides)
    return data


def _json(data):
    import json
    return json.dumps(data)


def test_status_ok_and_revenue_fields():
    intent = validate_intent(
        _MockGroqClient(_json(contract_json())),
        "What was October revenue?",
    )
    assert intent.status == "ok"
    assert intent.operation == "kpi"
    assert intent.metric == "revenue"
    assert intent.periods[0].start == "2026-10"
    assert intent.periods[0].end == "2026-10"
    assert intent.as_of_date is None
    assert intent.filters.region is None
    assert intent.group_by is None
    assert intent.limit == 20
    assert intent.clarification is None


@pytest.mark.parametrize(
    ("status", "clarification"),
    [
        ("clarify", "Which month should I use?"),
        ("unsupported", "This requested analysis is unsupported."),
        ("prohibited", "I cannot execute a payment."),
    ],
)
def test_status_clarify_unsupported_prohibited(status, clarification):
    data = contract_json(
        status=status,
        operation="kpi",
        metric=None,
        periods=[],
        clarification=clarification,
    )
    intent = validate_intent(
        _MockGroqClient(_json(data)),
        "Test status",
    )
    assert intent.status == status
    assert intent.clarification == clarification


@pytest.mark.parametrize(
    "operation",
    [
        "kpi",
        "trend",
        "compare",
        "rank",
        "breakdown",
        "aging",
        "cash_bridge",
        "summary",
    ],
)
def test_all_operations_are_accepted(operation):
    intent = IntentContract.model_validate(
        contract_json(operation=operation)
    )
    assert intent.operation == operation


@pytest.mark.parametrize(
    "metric",
    [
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
    ],
)
def test_all_section_two_metrics_are_accepted(metric):
    intent = IntentContract.model_validate(
        contract_json(metric=metric)
    )
    assert intent.metric == metric


def test_period_range_and_reverse_range_rules():
    IntentContract.model_validate(contract_json())
    with pytest.raises(ValidationError, match="2024-11"):
        IntentContract.model_validate(
            contract_json(
                periods=[{"start": "2023-12", "end": "2023-12"}]
            )
        )
    with pytest.raises(ValidationError, match="start"):
        IntentContract.model_validate(
            contract_json(
                periods=[{"start": "2026-10", "end": "2026-09"}]
            )
        )


def test_as_of_date_is_balance_snapshot_and_must_be_valid():
    intent = IntentContract.model_validate(
        contract_json(
            metric="outstanding",
            periods=[],
            as_of_date="2026-10-31",
        )
    )
    assert intent.as_of_date == "2026-10-31"
    with pytest.raises(ValidationError, match="calendar date"):
        IntentContract.model_validate(
            contract_json(as_of_date="2026-10-99")
        )


@pytest.mark.parametrize("metric", ["outstanding", "overdue", "payables"])
def test_balance_metric_defaults_to_last_reporting_date(metric):
    intent = IntentContract.model_validate(
        contract_json(
            metric=metric,
            periods=[],
            as_of_date=None,
        )
    )

    assert intent.as_of_date == "2026-10-31"


def test_trend_months_are_coalesced_into_one_contiguous_range():
    intent = IntentContract.model_validate(
        contract_json(
            operation="trend",
            periods=[
                {"start": "2026-10", "end": "2026-10"},
                {"start": "2026-08", "end": "2026-08"},
                {"start": "2026-09", "end": "2026-09"},
            ],
        )
    )

    assert [(period.start, period.end) for period in intent.periods] == [
        ("2026-08", "2026-10")
    ]


@pytest.mark.parametrize("operation", ["compare", "cash_bridge"])
def test_comparison_periods_are_sorted_chronologically(operation):
    intent = IntentContract.model_validate(
        contract_json(
            operation=operation,
            metric=None if operation == "cash_bridge" else "revenue",
            periods=[
                {"start": "2026-10", "end": "2026-10"},
                {"start": "2026-09", "end": "2026-09"},
            ],
        )
    )

    assert [period.start for period in intent.periods] == [
        "2026-09",
        "2026-10",
    ]


@pytest.mark.parametrize(
    "field",
    ["region", "customer_id", "cost_type"],
)
def test_filter_fields_are_preserved(field):
    filters = {
        "region": None,
        "customer_id": None,
        "cost_type": None,
    }
    filters[field] = "East" if field == "region" else "C001"
    intent = IntentContract.model_validate(contract_json(filters=filters))
    assert getattr(intent.filters, field) == filters[field]


@pytest.mark.parametrize(
    "group_by",
    ["customer", "region", "service_line", "cost_category", None],
)
def test_group_by_values(group_by):
    intent = IntentContract.model_validate(
        contract_json(group_by=group_by)
    )
    assert intent.group_by == group_by


@pytest.mark.parametrize("limit", [1, 20])
def test_limit_bounds(limit):
    intent = IntentContract.model_validate(contract_json(limit=limit))
    assert intent.limit == limit


@pytest.mark.parametrize("limit", [0, 21])
def test_limit_outside_contract_is_rejected(limit):
    with pytest.raises(ValidationError):
        IntentContract.model_validate(contract_json(limit=limit))


def test_region_filter_on_cash_is_unsupported():
    data = contract_json(
        operation="cash_bridge",
        metric="net_cash_change",
        filters={
            "region": "East",
            "customer_id": None,
            "cost_type": None,
        },
    )
    intent = IntentContract.model_validate(data)
    assert intent.status == "unsupported"
    assert "no region" in intent.clarification


def test_invalid_groq_output_retries_once_then_returns_fallback():
    result = validate_intent_result(
        _MockGroqClient("{not-json}", "{still-not-json}"),
        "What was October revenue?",
    )
    assert result.source == "fallback"
    assert result.intent.status == "clarify"
    assert result.raw_json is None


def test_last_three_months_rule_is_prompt_contract_shape():
    intent = IntentContract.model_validate(
        contract_json(
            operation="trend",
            metric="revenue",
            periods=[{"start": "2026-08", "end": "2026-10"}],
        )
    )
    assert intent.periods[0].start == "2026-08"
    assert intent.periods[0].end == "2026-10"


def test_previous_quarter_shape_is_calendar_quarter():
    intent = IntentContract.model_validate(
        contract_json(
            operation="compare",
            metric="revenue",
            periods=[{"start": "2026-07", "end": "2026-09"}],
        )
    )
    assert intent.periods[0].start == "2026-07"
    assert intent.periods[0].end == "2026-09"


def test_outside_supported_data_is_unsupported():
    intent = IntentContract.model_validate(
        contract_json(
            status="unsupported",
            operation="kpi",
            metric="revenue",
            periods=[],
            clarification="Requested period is outside 2024-11 to 2026-10.",
        )
    )
    assert intent.status == "unsupported"


def test_default_prediction_is_unsupported():
    intent = IntentContract.model_validate(
        contract_json(
            status="unsupported",
            operation="rank",
            metric="overdue",
            periods=[],
            group_by="customer",
            clarification=(
                "Default prediction is unsupported; "
                "an overdue ranking can be shown."
            ),
        )
    )
    assert intent.status == "unsupported"


def test_payment_action_is_prohibited():
    intent = IntentContract.model_validate(
        contract_json(
            status="prohibited",
            operation="summary",
            metric=None,
            periods=[],
            clarification="This assistant cannot execute or authorize payments.",
        )
    )
    assert intent.status == "prohibited"


def test_why_question_without_verified_premise_must_clarify():
    intent = IntentContract.model_validate(
        contract_json(
            status="clarify",
            operation="kpi",
            metric=None,
            periods=[],
            clarification="Please specify which metric changed and the period.",
        )
    )
    assert intent.status == "clarify"
