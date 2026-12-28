from pathlib import Path

import pandas as pd
import pytest

from src.data import load_csv_data
from src.metrics import (
    build_cash_bridge,
    build_monthly_summary,
    build_payables,
    build_receivables_aging,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


@pytest.fixture(scope="module")
def data():
    return load_csv_data(DATA_DIR)


@pytest.fixture(scope="module")
def monthly(data):
    return build_monthly_summary(data)


def _assert_inr(actual, expected):
    assert abs(float(actual) - float(expected)) <= 0.01


def test_monthly_summary_matches_all_reference_columns(monthly):
    reference = pd.read_csv(
        DATA_DIR / "monthly_financial_summary.csv",
        dtype={"month": "string"},
    )

    assert len(monthly) == 24
    assert monthly["month"].tolist() == reference["month"].tolist()

    for column in reference.columns:
        if column == "month":
            continue
        assert (monthly[column].sub(reference[column]).abs() <= 0.011).all(), (
            f"{column} differs from the reference summary"
        )


def test_golden_monthly_figures(monthly):
    october = monthly.loc[monthly["month"] == "2026-10"].iloc[0]
    september = monthly.loc[monthly["month"] == "2026-09"].iloc[0]
    august = monthly.loc[monthly["month"] == "2026-08"].iloc[0]

    _assert_inr(october["invoiced_revenue_inr"], 5250080.05)
    _assert_inr(september["invoiced_revenue_inr"], 4988908.45)
    _assert_inr(october["customer_collections_inr"], 6212711.32)
    _assert_inr(october["net_cash_change_inr"], -1156971.16)
    _assert_inr(october["closing_cash_inr"], 4692519.01)
    _assert_inr(september["closing_cash_inr"], 5849490.17)
    _assert_inr(august["closing_cash_inr"], 7242912.91)
    _assert_inr(monthly["closing_cash_inr"].min(), 234666.55)

    march = monthly.loc[
        monthly["month"] == "2025-03"
    ].iloc[0]
    assert march["closing_cash_inr"] == pytest.approx(234666.55, abs=0.01)


def test_golden_receivables_and_rankings(data):
    aging = build_receivables_aging(data, "2026-10-31")
    open_invoices = aging.loc[aging["outstanding_inr"] > 0.01]
    overdue = aging.loc[aging["is_overdue"]]

    assert len(open_invoices) == 47
    _assert_inr(open_invoices["outstanding_inr"].sum(), 10009548.13)
    assert len(overdue) == 24
    _assert_inr(overdue["outstanding_inr"].sum(), 5291562.49)

    by_region = (
        overdue.groupby("region", as_index=False)["outstanding_inr"]
        .sum()
        .set_index("region")["outstanding_inr"]
    )
    assert by_region["East"] == pytest.approx(1637338.19, abs=0.01)
    assert by_region["North"] == pytest.approx(1437104.06, abs=0.01)
    assert by_region["South"] == pytest.approx(1232946.33, abs=0.01)
    assert by_region["West"] == pytest.approx(984173.91, abs=0.01)

    top_customers = (
        overdue.groupby("customer_name", as_index=False)["outstanding_inr"]
        .sum()
        .sort_values("outstanding_inr", ascending=False)
        .head(3)
    )
    expected = [
        ("SilverOak Properties", 789831.69),
        ("Keystone Automotive", 789688.57),
        ("Marigold Foods", 691168.42),
    ]
    for (_, row), (customer, amount) in zip(
        top_customers.iterrows(), expected
    ):
        assert row["customer_name"] == customer
        _assert_inr(row["outstanding_inr"], amount)


def test_golden_payables(data):
    payables = build_payables(data, "2026-10-31")

    _assert_inr(payables["payables"], 1212472.84)
    _assert_inr(payables["overdue_payables"], 208195.77)


def test_october_cash_bridge(data, monthly):
    bridge = build_cash_bridge(monthly, "2026-10", data)

    _assert_inr(bridge["operating"], 3443028.84)
    _assert_inr(bridge["investing"], -3900000.00)
    _assert_inr(bridge["financing"], -700000.00)
    _assert_inr(
        bridge["net_change"],
        bridge["operating"] + bridge["investing"] + bridge["financing"],
    )


def test_comparison_orders_periods_and_calculates_change(data, monthly):
    from src.metrics import build_comparison

    comparison = build_comparison(
        data,
        monthly,
        "revenue",
        ["2026-10", "2026-09"],
    )

    assert comparison["period"].tolist() == ["2026-09", "2026-10"]
    _assert_inr(comparison["change_inr"].iloc[-1], 261171.60)
    assert comparison["change_percent"].iloc[-1] == pytest.approx(
        100 * 261171.60 / 4988908.45,
        abs=0.001,
    )


def test_comparison_zero_base_has_undefined_percent(data):
    from src.metrics import build_comparison

    monthly = pd.DataFrame(
        [
            {"month": "2026-09", "invoiced_revenue_inr": 0.0},
            {"month": "2026-10", "invoiced_revenue_inr": 100.0},
        ]
    )
    comparison = build_comparison(
        data,
        monthly,
        "revenue",
        ["2026-10", "2026-09"],
    )

    assert comparison["period"].tolist() == ["2026-09", "2026-10"]
    assert comparison["change_inr"].iloc[-1] == pytest.approx(100.0)
    assert pd.isna(comparison["change_percent"].iloc[-1])
