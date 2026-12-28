from pathlib import Path

import pytest

from src.analyst import answer_contract_intent
from src.intents import IntentContract


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _intent(
    operation="kpi",
    metric="revenue",
    periods=None,
    as_of_date=None,
    group_by=None,
    filters=None,
):
    return IntentContract.model_validate(
        {
            "status": "ok",
            "operation": operation,
            "metric": metric,
            "periods": (
                [{"start": "2026-10", "end": "2026-10"}]
                if periods is None and operation == "kpi"
                else (periods or [])
            ),
            "as_of_date": as_of_date,
            "filters": {
                "region": None,
                "customer_id": None,
                "cost_type": None,
                **(filters or {}),
            },
            "group_by": group_by,
            "limit": 20,
            "clarification": None,
        }
    )


@pytest.mark.parametrize(
    ("metric", "expected_sources"),
    [
        ("revenue", ["data/invoices.csv"]),
        ("collections", ["data/invoice_receipts.csv"]),
        ("supplier_payments", ["data/bill_payments.csv"]),
        ("operating_expenses", ["data/cash_movements.csv"]),
        (
            "operating_profit_proxy",
            [
                "data/invoices.csv",
                "data/bills.csv",
                "data/cash_movements.csv",
            ],
        ),
        ("other_cash_net", ["data/cash_movements.csv"]),
        (
            "net_cash_change",
            [
                "data/invoice_receipts.csv",
                "data/bill_payments.csv",
                "data/cash_movements.csv",
            ],
        ),
        (
            "closing_cash",
            [
                "data/opening_balance.csv",
                "data/invoice_receipts.csv",
                "data/bill_payments.csv",
                "data/cash_movements.csv",
            ],
        ),
        (
            "outstanding",
            [
                "data/invoices.csv",
                "data/invoice_receipts.csv",
                "data/customers.csv",
            ],
        ),
        (
            "overdue",
            [
                "data/invoices.csv",
                "data/invoice_receipts.csv",
                "data/customers.csv",
            ],
        ),
        (
            "days_past_due",
            [
                "data/invoices.csv",
                "data/invoice_receipts.csv",
                "data/customers.csv",
            ],
        ),
        (
            "payables",
            ["data/bills.csv", "data/bill_payments.csv"],
        ),
    ],
)
def test_kpi_source_files_are_metric_specific(metric, expected_sources):
    if metric == "days_past_due":
        periods = [{"start": "2026-10", "end": "2026-10"}]
    elif metric in {"outstanding", "overdue", "payables"}:
        periods = []
    else:
        periods = [{"start": "2026-10", "end": "2026-10"}]
    intent = _intent(
        metric=metric,
        periods=periods,
        as_of_date="2026-10-31",
    )

    answer = answer_contract_intent(DATA_DIR, "", intent)

    assert answer["status"] == "ok"
    assert answer["source_files"] == expected_sources


def test_trend_and_comparison_use_only_the_metric_source():
    trend = _intent(
        operation="trend",
        metric="revenue",
        periods=[{"start": "2026-08", "end": "2026-10"}],
    )
    comparison = _intent(
        operation="compare",
        metric="collections",
        periods=[
            {"start": "2026-09", "end": "2026-09"},
            {"start": "2026-10", "end": "2026-10"},
        ],
    )

    trend_answer = answer_contract_intent(DATA_DIR, "", trend)
    comparison_answer = answer_contract_intent(DATA_DIR, "", comparison)

    assert trend_answer["source_files"] == ["data/invoices.csv"]
    assert comparison_answer["source_files"] == [
        "data/invoice_receipts.csv"
    ]


@pytest.mark.parametrize("group_by", ["customer", "region"])
def test_rank_sources_include_customer_names_and_regions(group_by):
    intent = _intent(
        operation="rank",
        metric="overdue",
        as_of_date="2026-10-31",
        group_by=group_by,
    )

    answer = answer_contract_intent(DATA_DIR, "", intent)

    assert answer["status"] == "ok"
    assert answer["source_files"] == [
        "data/invoices.csv",
        "data/invoice_receipts.csv",
        "data/customers.csv",
    ]


def test_receivables_breakdown_and_aging_include_customer_dimension_source():
    breakdown = _intent(
        operation="breakdown",
        metric="overdue",
        periods=[{"start": "2026-10", "end": "2026-10"}],
        as_of_date="2026-10-31",
        group_by="region",
    )
    aging = _intent(
        operation="aging",
        metric="overdue",
        as_of_date="2026-10-31",
    )

    breakdown_answer = answer_contract_intent(DATA_DIR, "", breakdown)
    aging_answer = answer_contract_intent(DATA_DIR, "", aging)
    expected_sources = [
        "data/invoices.csv",
        "data/invoice_receipts.csv",
        "data/customers.csv",
    ]

    assert breakdown_answer["source_files"] == expected_sources
    assert aging_answer["source_files"] == expected_sources


def test_cash_bridge_sources_include_only_inputs_to_cash_bridge():
    intent = _intent(
        operation="cash_bridge",
        metric=None,
        periods=[
            {"start": "2026-09", "end": "2026-09"},
            {"start": "2026-10", "end": "2026-10"},
        ],
    )

    answer = answer_contract_intent(DATA_DIR, "", intent)

    assert answer["source_files"] == [
        "data/invoice_receipts.csv",
        "data/bill_payments.csv",
        "data/cash_movements.csv",
        "data/opening_balance.csv",
    ]


def test_summary_sources_are_the_union_of_displayed_monthly_metrics():
    intent = _intent(
        operation="summary",
        metric="revenue",
        periods=[{"start": "2026-10", "end": "2026-10"}],
    )

    answer = answer_contract_intent(DATA_DIR, "", intent)

    assert answer["source_files"] == [
        "data/invoices.csv",
        "data/invoice_receipts.csv",
        "data/bills.csv",
        "data/bill_payments.csv",
        "data/cash_movements.csv",
        "data/opening_balance.csv",
    ]


def test_unsupported_region_cash_has_no_sources_without_a_computed_answer():
    intent = _intent(
        operation="cash_bridge",
        metric="net_cash_change",
        periods=[
            {"start": "2026-09", "end": "2026-09"},
            {"start": "2026-10", "end": "2026-10"},
        ],
        filters={"region": "East"},
    )

    answer = answer_contract_intent(DATA_DIR, "", intent)

    assert answer["status"] == "unsupported"
    assert answer["source_files"] == []
