"""Deterministic financial calculations from CashPilot raw CSV data."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd


TODAY = pd.Timestamp("2026-10-31")


def _period_mask(series: pd.Series, period: str) -> pd.Series:
    start = pd.Period(period, freq="M").start_time
    end = pd.Period(period, freq="M").end_time
    return series.between(start, end)


def build_monthly_summary(
    data: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute the 24-month reference summary entirely from raw CSVs."""
    invoices = data["invoices"]
    receipts = data["invoice_receipts"]
    bills = data["bills"]
    bill_payments = data["bill_payments"]
    movements = data["cash_movements"]
    opening = data["opening_balance"]

    periods = pd.period_range("2024-11", "2026-10", freq="M")
    rows: list[dict[str, object]] = []
    closing_cash = float(opening.iloc[0]["opening_cash_inr"])

    for period in periods:
        month = str(period)
        invoice_mask = _period_mask(invoices["invoice_date"], month)
        receipt_mask = _period_mask(receipts["receipt_date"], month)
        bill_mask = _period_mask(bills["bill_date"], month)
        payment_mask = _period_mask(bill_payments["payment_date"], month)
        movement_mask = _period_mask(movements["movement_date"], month)

        revenue = invoices.loc[invoice_mask, "amount_inr"].sum()
        collections = receipts.loc[receipt_mask, "amount_inr"].sum()
        direct_bills = bills.loc[
            bill_mask & (bills["cost_type"] == "direct"), "amount_inr"
        ].sum()
        overhead_bills = bills.loc[
            bill_mask & (bills["cost_type"] == "overhead"), "amount_inr"
        ].sum()

        month_movements = movements.loc[movement_mask]
        operating_expenses = month_movements.loc[
            month_movements["profit_treatment"] == "operating_expense",
            "amount_inr",
        ].sum()
        supplier_payments = bill_payments.loc[
            payment_mask, "amount_inr"
        ].sum()

        signed = month_movements["amount_inr"].where(
            month_movements["direction"] == "IN",
            -month_movements["amount_inr"],
        )
        other_cash_net = signed.sum()
        net_cash_change = collections - supplier_payments + other_cash_net
        closing_cash += float(net_cash_change)

        rows.append(
            {
                "month": month,
                "invoiced_revenue_inr": round(float(revenue), 2),
                "customer_collections_inr": round(float(collections), 2),
                "supplier_bills_direct_inr": round(float(direct_bills), 2),
                "supplier_bills_overhead_inr": round(
                    float(overhead_bills), 2
                ),
                "operating_expenses_paid_inr": round(
                    float(operating_expenses), 2
                ),
                "operating_profit_proxy_inr": round(
                    float(
                        revenue
                        - direct_bills
                        - overhead_bills
                        - operating_expenses
                    ),
                    2,
                ),
                "supplier_payments_inr": round(
                    float(supplier_payments), 2
                ),
                "other_cash_net_inr": round(float(other_cash_net), 2),
                "net_cash_change_inr": round(float(net_cash_change), 2),
                "closing_cash_inr": round(float(closing_cash), 2),
            }
        )

    return pd.DataFrame(rows)


def build_receivables_aging(
    data: Mapping[str, pd.DataFrame],
    as_of_date: str | pd.Timestamp = "2026-10-31",
) -> pd.DataFrame:
    """Build invoice-level receivables aging at a reporting date."""
    as_of = pd.Timestamp(as_of_date)
    invoices = data["invoices"].copy()
    invoices = invoices.loc[invoices["invoice_date"] <= as_of]
    receipts = data["invoice_receipts"].copy()
    receipts = receipts.loc[receipts["receipt_date"] <= as_of]

    received = (
        receipts.groupby("invoice_id", as_index=False)["amount_inr"]
        .sum()
        .rename(columns={"amount_inr": "received_as_of_inr"})
    )

    aging = invoices.merge(
        received,
        on="invoice_id",
        how="left",
        validate="one_to_one",
    )
    aging["received_as_of_inr"] = aging["received_as_of_inr"].fillna(0)
    aging["outstanding_inr"] = (
        aging["amount_inr"] - aging["received_as_of_inr"]
    ).clip(lower=0).round(2)

    customers = data["customers"][["customer_id", "customer_name", "region"]].rename(
        columns={
            "customer_name": "customer_name_join",
            "region": "region_join",
        }
    )
    aging = aging.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one",
    )
    aging["customer_name"] = aging.pop("customer_name_join")
    aging["region"] = aging.pop("region_join")

    raw_days_past_due = (as_of - aging["due_date"]).dt.days
    aging["days_past_due"] = raw_days_past_due.clip(lower=0)
    aging["is_overdue"] = (
        (aging["outstanding_inr"] > 0.01)
        & (raw_days_past_due > 0)
    )

    def bucket(row: pd.Series) -> str:
        days = int(row["days_past_due"])
        if days == 0:
            return "Current"
        if days <= 30:
            return "1-30"
        if days <= 60:
            return "31-60"
        if days <= 90:
            return "61-90"
        return "90+"

    aging["aging_bucket"] = aging.apply(bucket, axis=1)
    return aging[
        [
            "invoice_id",
            "customer_id",
            "customer_name",
            "region",
            "invoice_date",
            "due_date",
            "amount_inr",
            "received_as_of_inr",
            "outstanding_inr",
            "days_past_due",
            "aging_bucket",
            "is_overdue",
        ]
    ]


def build_payables(
    data: Mapping[str, pd.DataFrame],
    as_of_date: str | pd.Timestamp = "2026-10-31",
) -> dict[str, float]:
    """Compute outstanding and overdue supplier payables."""
    as_of = pd.Timestamp(as_of_date)
    bills = data["bills"].loc[data["bills"]["bill_date"] <= as_of]
    payments = data["bill_payments"].loc[
        data["bill_payments"]["payment_date"] <= as_of
    ]
    paid = (
        payments.groupby("bill_id", as_index=False)["amount_inr"]
        .sum()
        .rename(columns={"amount_inr": "paid_as_of_inr"})
    )
    payables = bills.merge(
        paid,
        on="bill_id",
        how="left",
        validate="one_to_one",
    )
    payables["paid_as_of_inr"] = payables["paid_as_of_inr"].fillna(0)
    payables["outstanding_inr"] = (
        payables["amount_inr"] - payables["paid_as_of_inr"]
    ).clip(lower=0)
    overdue = payables.loc[
        (payables["outstanding_inr"] > 0.01)
        & ((as_of - payables["due_date"]).dt.days > 0)
    ]
    return {
        "payables": round(float(payables["outstanding_inr"].sum()), 2),
        "overdue_payables": round(
            float(overdue["outstanding_inr"].sum()), 2
        ),
    }


def build_cash_bridge(
    monthly_summary: pd.DataFrame,
    period: str,
    data: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, float]:
    """Return operating, investing and financing cash bridge amounts."""
    row = monthly_summary.loc[
        monthly_summary["month"] == period
    ]
    if row.empty:
        raise ValueError(f"No monthly summary found for period '{period}'.")
    row = row.iloc[0]

    if data is None:
        operating = (
            row["customer_collections_inr"]
            - row["supplier_payments_inr"]
            - row["operating_expenses_paid_inr"]
        )
        investing = 0.0
        financing = 0.0
    else:
        movements = data["cash_movements"]
        mask = _period_mask(movements["movement_date"], period)
        month_movements = movements.loc[mask]
        signed = month_movements["amount_inr"].where(
            month_movements["direction"] == "IN",
            -month_movements["amount_inr"],
        )

        operating = (
            row["customer_collections_inr"]
            - row["supplier_payments_inr"]
            - row["operating_expenses_paid_inr"]
            - month_movements.loc[
                month_movements["profit_treatment"] == "other_cash",
                "amount_inr",
            ].sum()
        )
        investing = signed[
            month_movements["profit_treatment"] == "investing"
        ].sum()
        financing = signed[
            month_movements["profit_treatment"] == "financing"
        ].sum()

    operating = round(float(operating), 2)
    investing = round(float(investing), 2)
    financing = round(float(financing), 2)
    net_change = round(
        float(row["net_cash_change_inr"]), 2
    )
    return {
        "operating": operating,
        "investing": investing,
        "financing": financing,
        "net_change": net_change,
    }


METRIC_DEFINITIONS = {
    "revenue": "Invoice amounts by invoice_date.",
    "collections": "Receipt amounts by receipt_date.",
    "supplier_payments": "Bill payment amounts by payment_date.",
    "operating_expenses": "Cash movements with profit_treatment = operating_expense.",
    "operating_profit_proxy": "Revenue minus direct bills, overhead bills and operating expenses.",
    "other_cash_net": "All cash movements: IN positive and OUT negative.",
    "net_cash_change": "Collections minus supplier payments plus other cash net.",
    "closing_cash": "Opening cash plus cumulative monthly net cash change.",
    "outstanding": "Invoice amount minus receipts on or before the as-of date.",
    "days_past_due": "As-of date minus due date.",
    "overdue": "Outstanding greater than zero and days past due greater than zero.",
    "payables": "Bill amount minus bill payments on or before the as-of date.",
}


def get_kpi(
    data: Mapping[str, pd.DataFrame],
    monthly_summary: pd.DataFrame,
    metric: str,
    period: str | None = None,
    as_of_date: str | pd.Timestamp | None = None,
) -> tuple[float, pd.DataFrame]:
    """Return one metric value and a one-row table."""
    if metric in {
        "revenue",
        "collections",
        "supplier_payments",
        "operating_expenses",
        "operating_profit_proxy",
        "other_cash_net",
        "net_cash_change",
        "closing_cash",
    }:
        if not period:
            raise ValueError(f"{metric} requires a reporting month.")
        row = monthly_summary.loc[monthly_summary["month"] == period]
        if row.empty:
            raise ValueError(f"No monthly data found for {period}.")
        columns = {
            "revenue": "invoiced_revenue_inr",
            "collections": "customer_collections_inr",
            "supplier_payments": "supplier_payments_inr",
            "operating_expenses": "operating_expenses_paid_inr",
            "operating_profit_proxy": "operating_profit_proxy_inr",
            "other_cash_net": "other_cash_net_inr",
            "net_cash_change": "net_cash_change_inr",
            "closing_cash": "closing_cash_inr",
        }
        value = float(row.iloc[0][columns[metric]])
        table = row[[ "month", columns[metric] ]].rename(
            columns={columns[metric]: metric}
        )
        return round(value, 2), table

    snapshot = pd.Timestamp(as_of_date or TODAY)
    if metric in {"outstanding", "overdue", "days_past_due"}:
        aging = build_receivables_aging(data, snapshot)
        if metric == "outstanding":
            value = aging["outstanding_inr"].sum()
            table = aging.groupby("region", as_index=False)["outstanding_inr"].sum()
        elif metric == "overdue":
            overdue = aging.loc[aging["is_overdue"]]
            value = overdue["outstanding_inr"].sum()
            table = overdue.groupby("region", as_index=False)["outstanding_inr"].sum()
        else:
            open_items = aging.loc[aging["outstanding_inr"] > 0.01]
            value = open_items["days_past_due"].max() if not open_items.empty else 0
            table = open_items[
                ["invoice_id", "customer_name", "days_past_due"]
            ]
        return round(float(value), 2), table

    if metric == "payables":
        value = build_payables(data, snapshot)["payables"]
        return float(value), pd.DataFrame(
            [{"metric": "payables", "value": value}]
        )

    raise ValueError(f"Unsupported metric: {metric}")


def build_trend(
    data: Mapping[str, pd.DataFrame],
    monthly_summary: pd.DataFrame,
    metric: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Return a metric trend for an inclusive month range."""
    columns = {
        "revenue": "invoiced_revenue_inr",
        "collections": "customer_collections_inr",
        "supplier_payments": "supplier_payments_inr",
        "operating_expenses": "operating_expenses_paid_inr",
        "operating_profit_proxy": "operating_profit_proxy_inr",
        "other_cash_net": "other_cash_net_inr",
        "net_cash_change": "net_cash_change_inr",
        "closing_cash": "closing_cash_inr",
    }
    if metric not in columns:
        raise ValueError(
            f"{metric} trend is unsupported; use a monthly summary metric."
        )
    column = columns[metric]
    table = monthly_summary.loc[
        monthly_summary["month"].between(start, end),
        ["month", column],
    ].rename(columns={column: metric})
    if table.empty:
        raise ValueError(f"No trend data found from {start} through {end}.")
    return table


def build_comparison(
    data: Mapping[str, pd.DataFrame],
    monthly_summary: pd.DataFrame,
    metric: str,
    periods: list[str],
) -> pd.DataFrame:
    """Return chronologically ordered values and change from the first period."""
    if not periods:
        raise ValueError("A comparison requires at least one period.")
    rows = []
    for period in sorted(set(periods)):
        value, _ = get_kpi(
            data,
            monthly_summary,
            metric,
            period=period,
        )
        rows.append({"period": period, "metric": metric, "value": value})
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError("No comparison data found.")
    table["change_inr"] = float("nan")
    table["change_percent"] = float("nan")
    if len(table) >= 2:
        base = float(table.iloc[0]["value"])
        current = float(table.iloc[-1]["value"])
        change = round(current - base, 2)
        change_percent = (change / base * 100) if base != 0 else float("nan")
        table.loc[table.index[-1], "change_inr"] = change
        table.loc[table.index[-1], "change_percent"] = change_percent
    return table


def rank_outstanding(
    data: Mapping[str, pd.DataFrame],
    as_of_date: str | pd.Timestamp,
    group_by: str,
    limit: int,
    overdue_only: bool = False,
    region: str | None = None,
) -> pd.DataFrame:
    """Rank receivables by customer or region."""
    aging = build_receivables_aging(data, as_of_date)
    if region is not None:
        aging = aging.loc[
            aging["region"].str.casefold() == region.casefold()
        ]
    if overdue_only:
        aging = aging.loc[aging["is_overdue"]]
    if group_by not in {"customer", "region"}:
        raise ValueError(
            f"Outstanding ranking by {group_by} is unsupported."
        )
    column = "customer_name" if group_by == "customer" else "region"
    table = (
        aging.groupby(column, as_index=False)["outstanding_inr"]
        .sum()
        .rename(columns={column: group_by, "outstanding_inr": "outstanding"})
        .sort_values("outstanding", ascending=False)
        .head(limit)
    )
    return table


def build_breakdown(
    data: Mapping[str, pd.DataFrame],
    monthly_summary: pd.DataFrame,
    metric: str,
    period: str | None,
    group_by: str,
) -> pd.DataFrame:
    """Break down a supported metric by an allowed group."""
    if metric in {"outstanding", "overdue", "payables"}:
        snapshot = period or "2026-10"
        snapshot_date = pd.Period(snapshot, freq="M").end_time
        aging = build_receivables_aging(data, snapshot_date)
        if metric == "overdue":
            aging = aging.loc[aging["is_overdue"]]
        if group_by not in {"customer", "region", "service_line"}:
            raise ValueError(
                f"Breakdown by {group_by} is unsupported for {metric}."
            )
        if group_by == "customer":
            column = "customer_name"
        elif group_by == "region":
            column = "region"
        else:
            # Invoice service line is not retained by aging; add it explicitly.
            aging = aging.merge(
                data["invoices"][["invoice_id", "service_line"]],
                on="invoice_id",
                how="left",
                validate="one_to_one",
            )
            column = "service_line"
        return (
            aging.groupby(column, as_index=False)["outstanding_inr"]
            .sum()
            .rename(columns={column: group_by, "outstanding_inr": metric})
            .sort_values(metric, ascending=False)
        )

    if metric not in {
        "revenue",
        "collections",
        "supplier_payments",
        "operating_expenses",
    }:
        raise ValueError(f"Breakdown for {metric} is unsupported.")
    if group_by not in {"customer", "region", "service_line", "cost_category"}:
        raise ValueError(f"Breakdown by {group_by} is unsupported.")
    raise ValueError(
        f"Breakdown for {metric} by {group_by} is not implemented "
        "for this Stage 4 contract."
    )


def build_summary(
    data: Mapping[str, pd.DataFrame],
    monthly_summary: pd.DataFrame,
    metric: str,
    period: str,
) -> pd.DataFrame:
    """Build a compact KPI summary table for one period."""
    columns = [
        "invoiced_revenue_inr",
        "customer_collections_inr",
        "supplier_payments_inr",
        "operating_expenses_paid_inr",
        "operating_profit_proxy_inr",
        "net_cash_change_inr",
        "closing_cash_inr",
    ]
    row = monthly_summary.loc[monthly_summary["month"] == period]
    if row.empty:
        raise ValueError(f"No summary data found for {period}.")
    table = row[["month"] + columns].copy()
    table = table.rename(
        columns={
            "invoiced_revenue_inr": "revenue",
            "customer_collections_inr": "collections",
            "supplier_payments_inr": "supplier_payments",
            "operating_expenses_paid_inr": "operating_expenses",
            "operating_profit_proxy_inr": "operating_profit_proxy",
            "net_cash_change_inr": "net_cash_change",
            "closing_cash_inr": "closing_cash",
        }
    )
    return table
