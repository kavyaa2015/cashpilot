"""Deterministic execution of approved thin-slice analysis questions."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from src.data import load_csv_data
from src.formatting import format_date, format_month
from src.llm import identify_thin_slice_intent
from src.metrics import (
    METRIC_DEFINITIONS,
    build_breakdown,
    build_cash_bridge,
    build_comparison,
    build_monthly_summary,
    build_receivables_aging,
    build_summary,
    build_trend,
    get_kpi,
    rank_outstanding,
)
from src.intents import IntentContract


_RECEIVABLE_SOURCE_FILES = (
    "data/invoices.csv",
    "data/invoice_receipts.csv",
    "data/customers.csv",
)
_CASH_BRIDGE_SOURCE_FILES = (
    "data/invoice_receipts.csv",
    "data/bill_payments.csv",
    "data/cash_movements.csv",
    "data/opening_balance.csv",
)
_SUMMARY_SOURCE_FILES = (
    "data/invoices.csv",
    "data/invoice_receipts.csv",
    "data/bills.csv",
    "data/bill_payments.csv",
    "data/cash_movements.csv",
    "data/opening_balance.csv",
)
_METRIC_SOURCE_FILES = {
    "revenue": ("data/invoices.csv",),
    "collections": ("data/invoice_receipts.csv",),
    "supplier_payments": ("data/bill_payments.csv",),
    "operating_expenses": ("data/cash_movements.csv",),
    "operating_profit_proxy": (
        "data/invoices.csv",
        "data/bills.csv",
        "data/cash_movements.csv",
    ),
    "other_cash_net": ("data/cash_movements.csv",),
    "net_cash_change": (
        "data/invoice_receipts.csv",
        "data/bill_payments.csv",
        "data/cash_movements.csv",
    ),
    "closing_cash": (
        "data/opening_balance.csv",
        "data/invoice_receipts.csv",
        "data/bill_payments.csv",
        "data/cash_movements.csv",
    ),
    "outstanding": _RECEIVABLE_SOURCE_FILES,
    "overdue": _RECEIVABLE_SOURCE_FILES,
    "days_past_due": _RECEIVABLE_SOURCE_FILES,
    "payables": ("data/bills.csv", "data/bill_payments.csv"),
}


def _source_files_for_answer(operation: str, metric: str | None) -> list[str]:
    if operation == "cash_bridge":
        return list(_CASH_BRIDGE_SOURCE_FILES)
    if operation == "summary":
        return list(_SUMMARY_SOURCE_FILES)
    if operation in {"rank", "aging"} or (
        operation == "breakdown"
        and metric in {"outstanding", "overdue", "payables"}
    ):
        return list(_RECEIVABLE_SOURCE_FILES)
    return list(_METRIC_SOURCE_FILES.get(metric, ()))


def answer_revenue_question(
    data_dir: str | Path,
    question: str,
    *,
    client: Any | None = None,
    model: str | None = None,
) -> str:
    """Answer a revenue KPI question from a Groq-selected intent."""
    intent = identify_thin_slice_intent(
        question,
        client=client,
        model=model,
    )
    periods = intent.get("periods", [])
    if (
        intent.get("operation") != "kpi"
        or intent.get("metric") != "revenue"
        or len(periods) != 1
    ):
        return "This thin slice supports only revenue questions for a named month."

    period = periods[0]
    start = period.get("start")
    end = period.get("end")
    if not isinstance(start, str) or not isinstance(end, str) or start != end:
        return "Please ask for revenue for one month."

    data = load_csv_data(data_dir)
    monthly = build_monthly_summary(data)
    row = monthly.loc[monthly["month"] == start]
    if row.empty:
        return f"No revenue data is available for {start}."

    amount = float(row.iloc[0]["invoiced_revenue_inr"])
    year, month = start.split("-")
    month_name = [
        "", "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ][int(month)]
    return (
        f"Observed: October 2026 revenue was INR {amount:,.2f}, "
        f"calculated from invoice issue dates in {month_name} {year}."
        if start == "2026-10"
        else (
            f"Observed: {month_name} {year} revenue was INR {amount:,.2f}, "
            f"calculated from invoice issue dates."
        )
    )


def answer_contract_intent(
    data_dir: str | Path | Mapping[str, pd.DataFrame],
    question: str,
    intent: IntentContract,
) -> dict:
    """Route a validated contract intent with safe clarification/refusal."""
    if intent.status == "clarify":
        return {
            "status": "clarify",
            "facts": [],
            "table": [],
            "definition": None,
            "source_files": [],
            "filters": intent.filters.model_dump(),
            "period": None,
            "answer": f"Clarify: {intent.clarification}",
        }
    if intent.status == "unsupported":
        return {
            "status": "unsupported",
            "facts": [],
            "table": [],
            "definition": None,
            "source_files": [],
            "filters": intent.filters.model_dump(),
            "period": None,
            "answer": f"Unsupported: {intent.clarification}",
        }
    if intent.status == "prohibited":
        return {
            "status": "prohibited",
            "facts": [],
            "table": [],
            "definition": None,
            "source_files": [],
            "filters": intent.filters.model_dump(),
            "period": None,
            "answer": f"Prohibited: {intent.clarification}",
        }

    data = (
        data_dir
        if isinstance(data_dir, Mapping)
        else load_csv_data(data_dir)
    )
    monthly = build_monthly_summary(data)
    filters = intent.filters.model_dump()
    as_of = intent.as_of_date or "2026-10-31"
    if intent.operation in {"compare", "cash_bridge"} and intent.periods:
        period_text = intent.periods[-1].end
    elif intent.operation == "trend" and intent.periods:
        period_text = (
            f"{intent.periods[0].start} to {intent.periods[-1].end}"
            if len(intent.periods) > 1
            or intent.periods[0].start != intent.periods[0].end
            else intent.periods[0].start
        )
    else:
        period_text = intent.periods[0].start if intent.periods else as_of

    if (
        intent.filters.region is not None
        and (
            intent.operation == "cash_bridge"
            or intent.metric
            in {"net_cash_change", "closing_cash", "other_cash_net"}
        )
    ):
        return {
            "status": "unsupported",
            "facts": [],
            "table": [],
            "definition": METRIC_DEFINITIONS.get(intent.metric),
            "source_files": ["data/cash_movements.csv"],
            "filters": filters,
            "period": period_text,
            "answer": (
                "Unsupported: region filtering is unavailable for company-wide "
                "cash because cash movements have no region."
            ),
        }

    if intent.metric is None and intent.operation != "cash_bridge":
        return {
            "status": "unsupported",
            "facts": [],
            "table": [],
            "definition": None,
            "source_files": [],
            "filters": filters,
            "period": period_text,
            "answer": "Unsupported: this operation requires a metric.",
        }

    source_files = _source_files_for_answer(
        intent.operation,
        intent.metric,
    )

    try:
        facts = []
        table = None

        if intent.operation == "kpi":
            if len(intent.periods) != 1 and intent.metric not in {
                "outstanding",
                "overdue",
                "payables",
                "days_past_due",
            }:
                raise ValueError("A KPI requires exactly one reporting period.")
            period = intent.periods[0].start if intent.periods else None
            value, table = get_kpi(
                data,
                monthly,
                intent.metric,
                period=period,
                as_of_date=as_of,
            )
            facts.append({
                "id": f"{intent.metric}_{(period or as_of).replace('-', '_')}",
                "value": value,
                "unit": "INR",
                "period": period or as_of,
            })

        elif intent.operation == "trend":
            if not intent.periods:
                raise ValueError("A trend requires a reporting period range.")
            trend_tables = [
                build_trend(
                    data,
                    monthly,
                    intent.metric,
                    period.start,
                    period.end,
                )
                for period in intent.periods
            ]
            table = (
                pd.concat(trend_tables, ignore_index=True)
                .drop_duplicates("month")
                .sort_values("month")
                .reset_index(drop=True)
            )
            facts = [
                {
                    "id": f"{intent.metric}_{row['month'].replace('-', '_')}",
                    "value": float(row[intent.metric]),
                    "unit": "INR",
                    "period": row["month"],
                }
                for _, row in table.iterrows()
            ]

        elif intent.operation == "compare":
            if len(intent.periods) < 2:
                raise ValueError("A comparison requires at least two periods.")
            periods = [period.start for period in intent.periods]
            table = build_comparison(
                data,
                monthly,
                intent.metric,
                periods,
            )
            facts = [
                {
                    "id": f"{intent.metric}_{row['period'].replace('-', '_')}",
                    "value": float(row["value"]),
                    "unit": "INR",
                    "period": row["period"],
                }
                for _, row in table.iterrows()
            ]
            last = table.iloc[-1]
            if len(table) >= 2:
                facts.append(
                    {
                        "id": f"{intent.metric}_change_inr",
                        "value": float(last["change_inr"]),
                        "unit": "INR",
                        "period": (
                            f"{table.iloc[0]['period']} to {last['period']}"
                        ),
                    }
                )
                if last["change_percent"] == last["change_percent"]:
                    facts.append(
                        {
                            "id": f"{intent.metric}_change_percent",
                            "value": float(last["change_percent"]),
                            "unit": "%",
                            "period": (
                                f"{table.iloc[0]['period']} to {last['period']}"
                            ),
                        }
                    )

        elif intent.operation == "rank":
            if intent.metric not in {"outstanding", "overdue"}:
                raise ValueError(
                    f"Ranking is unsupported for metric {intent.metric}."
                )
            if intent.group_by not in {"customer", "region"}:
                raise ValueError(
                    "Outstanding ranking requires customer or region grouping."
                )
            table = rank_outstanding(
                data,
                as_of,
                intent.group_by,
                intent.limit,
                overdue_only=(intent.metric == "overdue"),
                region=filters.get("region"),
            )
            facts = [
                {
                    "id": f"{row[intent.group_by].replace(' ', '_').lower()}",
                    "label": str(row[intent.group_by]),
                    "value": float(row["outstanding"]),
                    "unit": "INR",
                    "period": as_of,
                }
                for _, row in table.iterrows()
            ]

        elif intent.operation == "breakdown":
            if intent.group_by is None:
                raise ValueError(
                    "A breakdown requires customer, region, service_line or cost_category."
                )
            period = intent.periods[0].start if intent.periods else as_of[:7]
            table = build_breakdown(
                data,
                monthly,
                intent.metric,
                period,
                intent.group_by,
            )
            facts = [
                {
                    "id": f"{intent.metric}_{str(row[intent.group_by]).replace(' ', '_').lower()}",
                    "label": str(row[intent.group_by]),
                    "value": float(row[intent.metric]),
                    "unit": "INR",
                    "period": period,
                }
                for _, row in table.iterrows()
            ]

        elif intent.operation == "aging":
            aging = build_receivables_aging(data, as_of)
            if intent.metric == "overdue":
                aging = aging.loc[aging["is_overdue"]]
            table = aging[
                [
                    "invoice_id",
                    "customer_name",
                    "region",
                    "outstanding_inr",
                    "days_past_due",
                    "aging_bucket",
                ]
            ]
            facts = [
                {
                    "id": f"outstanding_{as_of.replace('-', '_')}",
                    "value": float(table["outstanding_inr"].sum()),
                    "unit": "INR",
                    "period": as_of,
                }
            ]

        elif intent.operation == "cash_bridge":
            if len(intent.periods) < 2:
                raise ValueError(
                    "A cash bridge comparison requires a prior and reported period."
                )
            periods = sorted({period.start for period in intent.periods})
            if len(periods) < 2:
                raise ValueError(
                    "A cash bridge comparison requires a prior and reported period."
                )
            previous = periods[0]
            reported = periods[-1]
            previous_bridge = build_cash_bridge(monthly, previous, data)
            reported_bridge = build_cash_bridge(monthly, reported, data)
            table = monthly.loc[
                monthly["month"].isin(periods),
                [
                    "month",
                    "customer_collections_inr",
                    "supplier_payments_inr",
                    "operating_expenses_paid_inr",
                    "other_cash_net_inr",
                    "net_cash_change_inr",
                    "closing_cash_inr",
                ],
            ]
            facts = []
            for bridge_period, bridge in (
                (previous, previous_bridge),
                (reported, reported_bridge),
            ):
                suffix = bridge_period.replace("-", "_")
                facts.extend(
                    [
                        {
                            "id": f"net_cash_change_{suffix}",
                            "value": bridge["net_change"],
                            "unit": "INR",
                            "period": bridge_period,
                        },
                        {
                            "id": f"closing_cash_{suffix}",
                            "value": float(
                                monthly.loc[
                                    monthly["month"] == bridge_period,
                                    "closing_cash_inr",
                                ].iloc[0]
                            ),
                            "unit": "INR",
                            "period": bridge_period,
                        },
                        *[
                            {
                                "id": f"{group}_{suffix}",
                                "value": bridge[group],
                                "unit": "INR",
                                "period": bridge_period,
                            }
                            for group in (
                                "operating",
                                "investing",
                                "financing",
                            )
                        ],
                    ]
                )

        elif intent.operation == "summary":
            if len(intent.periods) != 1:
                raise ValueError("A summary requires exactly one reporting period.")
            period = intent.periods[0].start
            table = build_summary(data, monthly, intent.metric, period)
            facts = [
                {
                    "id": f"{column}_{period.replace('-', '_')}",
                    "value": float(row[column]),
                    "unit": "INR",
                    "period": period,
                }
                for column in table.columns
                if column != "month"
                for _, row in table.iterrows()
            ]

        else:
            raise ValueError(
                f"Unsupported operation: {intent.operation}"
            )

        result_scope = None
        if intent.operation == "rank":
            rows_returned = len(table)
            result_scope = {
                "rows_returned": rows_returned,
                "row_limit": intent.limit,
                "ranking_is_exhaustive": rows_returned < intent.limit,
                "description": (
                    f"Top {intent.limit} ranked rows only; the result is not "
                    "an exhaustive listing."
                    if rows_returned >= intent.limit
                    else "All ranked rows fit within the requested row limit."
                ),
            }
        return {
            "status": "ok",
            "operation": intent.operation,
            "metric": intent.metric,
            "facts": facts,
            "table": (
                table.to_dict(orient="records")
                if hasattr(table, "to_dict")
                else table
            ),
            "definition": (
                "Operating = collections minus supplier payments, operating "
                "expenses and tax prepayment; investing and financing are "
                "the signed cash movements in those categories."
                if intent.operation == "cash_bridge"
                else METRIC_DEFINITIONS.get(intent.metric)
            ),
            "source_files": source_files,
            "filters": filters,
            "period": period_text,
            "result_scope": result_scope,
            "answer": _format_answer(intent, facts, table),
        }
    except ValueError as exc:
        return {
            "status": "unsupported",
            "facts": [],
            "table": [],
            "definition": METRIC_DEFINITIONS.get(intent.metric),
            "source_files": source_files,
            "filters": filters,
            "period": period_text,
            "answer": f"Unsupported: {exc}",
        }


def _format_answer(intent: IntentContract, facts: list[dict], table) -> str:
    if intent.operation == "rank" and table is not None and not table.empty:
        first = table.iloc[0]
        label = intent.group_by or "group"
        name = first.get(label, "Unknown")
        amount = float(first.get("outstanding", 0))
        region_context = (
            f" in {intent.filters.region}"
            if intent.filters.region
            else ""
        )
        return (
            f"Observed: {name} has the largest {intent.metric} balance"
            f"{region_context}, "
            f"INR {amount:,.2f} as of "
            f"{format_date(intent.as_of_date or '2026-10-31')}."
        )
    if intent.operation == "compare" and table is not None:
        values = ", ".join(
            f"{format_month(row['period'])}: INR {float(row['value']):,.2f}"
            for _, row in table.iterrows()
        )
        if len(table) >= 2:
            latest = table.iloc[-1]
            change = float(latest["change_inr"])
            percent = latest["change_percent"]
            percent_text = (
                "percentage change is undefined because the base is zero"
                if percent != percent
                else f"{float(percent):.2f}%"
            )
            change_text = (
                f"absolute change {change:+,.2f} INR "
                f"({percent_text})"
            )
        else:
            change_text = "change not available for a single period"
        return (
            f"Observed {intent.metric} by period in chronological order: "
            f"{values}. {change_text}."
        )
    if intent.operation == "trend" and table is not None:
        values = ", ".join(
            f"{format_month(row['month'])}: INR {float(row[intent.metric]):,.2f}"
            for _, row in table.iterrows()
        )
        return f"Observed {intent.metric} trend: {values}."
    if intent.operation == "breakdown" and table is not None:
        group_by = intent.group_by or "group"
        values = ", ".join(
            f"{row[group_by]}: INR {float(row[intent.metric]):,.2f}"
            for _, row in table.iterrows()
        )
        if intent.metric in {"outstanding", "overdue", "payables"}:
            snapshot = format_date(
                intent.as_of_date
                or (
                    str(pd.Period(intent.periods[0].start, freq="M").end_time.date())
                    if intent.periods
                    else "2026-10-31"
                )
            )
            return (
                f"Observed {intent.metric} by {group_by} as of "
                f"{snapshot}: {values}."
            )
        period = intent.periods[0].start if intent.periods else "2026-10"
        return (
            f"Observed {intent.metric} by {group_by} for "
            f"{format_month(period)}: {values}."
        )
    if intent.operation == "cash_bridge":
        values = []
        for fact in facts:
            suffix = "_" + fact["period"].replace("-", "_")
            name = fact["id"][:-len(suffix)]
            values.append(
                f"{format_month(fact['period'])} {name} "
                f"INR {float(fact['value']):,.2f}"
            )
        return "Observed cash bridge facts: " + ", ".join(values) + "."
    if intent.operation == "kpi" and facts:
        fact = facts[0]
        metric_label = {
            "closing_cash": "closing cash",
        }.get(intent.metric, intent.metric)
        if intent.metric in {"outstanding", "overdue", "payables", "days_past_due"}:
            period = f"as of {format_date(fact['period'])}"
        elif intent.metric == "closing_cash":
            month_end = pd.Period(fact["period"], freq="M").end_time.date()
            period = f"at {format_date(str(month_end))}"
        else:
            period = f"for {format_month(fact['period'])}"
        return (
            f"Observed {metric_label} {period}: "
            f"INR {float(fact['value']):,.2f}."
        )
    if intent.operation == "aging" and facts:
        return (
            f"Observed {intent.metric} as of "
            f"{format_date(facts[0]['period'])}: "
            f"INR {float(facts[0]['value']):,.2f}."
        )
    if intent.operation == "summary" and facts:
        return (
            f"Observed financial summary for {format_month(facts[0]['period'])}; "
            "see the returned KPI table."
        )
    return "Observed computed results are available in the returned table."
