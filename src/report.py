"""Offline UTF-8 HTML report and result exports."""

from __future__ import annotations

from collections.abc import Mapping
from html import escape
from typing import Any

import pandas as pd

from src.charts import (
    build_dashboard_charts,
    render_svg_bar_chart,
    render_svg_line_chart,
)
from src.formatting import format_inr, format_month
from src.metrics import build_cash_bridge, rank_outstanding


def _table(frame: pd.DataFrame) -> str:
    return frame.to_html(index=False, border=0, classes="data-table")


def _executive_summary_lines(
    period: str,
    kpis: Mapping[str, float],
    overdue_customers: pd.DataFrame,
) -> list[str]:
    month = format_month(period)
    leader = (
        str(overdue_customers.iloc[0]["customer"])
        if not overdue_customers.empty
        else "No overdue customer balance"
    )
    return [
        f"Reporting month: {month}.",
        f"Revenue was {format_inr(kpis['revenue'])}.",
        f"Customer collections were {format_inr(kpis['collections'])}.",
        f"Closing cash was {format_inr(kpis['closing_cash'])}.",
        f"Operating profit proxy was {format_inr(kpis['operating_profit_proxy'])}.",
        f"Overdue receivables were {format_inr(kpis['overdue'])}.",
        f"The largest overdue customer balance was associated with {leader}.",
        "The profit proxy is not audited profit or a cash-flow measure.",
        "Cash movements describe recorded categories, not transaction motives.",
        "Receivables are evaluated as of the stated reporting date.",
        "The report uses the supplied synthetic CSV data only.",
        "All figures require human review before business decisions.",
    ]


def generate_html_report(
    data: Mapping[str, pd.DataFrame],
    period: str = "2026-10",
    as_of_date: str = "2026-10-31",
) -> str:
    """Generate an offline HTML report using the same functions as chat/dashboard."""
    charts = build_dashboard_charts(data, period, as_of_date)
    monthly = charts["monthly_summary"]
    kpis = charts["kpis"]
    overdue_customers = rank_outstanding(
        data, as_of_date, "customer", 10, overdue_only=True
    )
    overdue_customers_display = overdue_customers.copy()
    overdue_customers_display["outstanding"] = overdue_customers_display[
        "outstanding"
    ].map(format_inr)
    bridge = build_cash_bridge(monthly, period, data)
    bridge_frame = pd.DataFrame(
        [{"category": category, "amount": value}
         for category, value in bridge.items()]
    )
    profit_cash = monthly.loc[
        monthly["month"] == period,
        [
            "month",
            "operating_profit_proxy_inr",
            "net_cash_change_inr",
            "closing_cash_inr",
        ],
    ].rename(
        columns={
            "month": "period",
            "operating_profit_proxy_inr": "operating_profit_proxy",
            "net_cash_change_inr": "net_cash_change",
            "closing_cash_inr": "closing_cash",
        }
    )
    profit_cash["period"] = profit_cash["period"].map(format_month)
    for column in ("operating_profit_proxy", "net_cash_change", "closing_cash"):
        profit_cash[column] = profit_cash[column].map(format_inr)
    summary = _executive_summary_lines(period, kpis, overdue_customers)
    summary_html = "\n".join(f"<li>{escape(line)}</li>" for line in summary)
    kpi_frame = pd.DataFrame(
        [
            {"Metric": "Revenue", "Value": format_inr(kpis["revenue"])},
            {"Metric": "Customer collections", "Value": format_inr(kpis["collections"])},
            {"Metric": "Closing cash", "Value": format_inr(kpis["closing_cash"])},
            {"Metric": "Operating profit proxy", "Value": format_inr(kpis["operating_profit_proxy"])},
            {"Metric": "Overdue receivables", "Value": format_inr(kpis["overdue"])},
        ]
    )
    monthly_chart = render_svg_line_chart(
        charts["revenue_collections"],
        "month",
        ("revenue", "collections"),
        "Monthly revenue and collections (INR)",
    )
    cash_chart = render_svg_bar_chart(
        bridge_frame,
        "category",
        "amount",
        f"Cash bridge — {format_month(period)}",
    )
    customer_chart = render_svg_bar_chart(
        overdue_customers.head(8),
        "customer",
        "outstanding",
        "Largest overdue customer balances",
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CashPilot AI — {escape(format_month(period))}</title>
<style>
body {{ font-family: Arial, sans-serif; color: #17212b; margin: 2rem auto; max-width: 1000px; padding: 0 1rem; }}
h1, h2 {{ color: #164e63; }} .disclosure {{ background: #fff3cd; padding: 1rem; }}
.data-table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 2rem; }}
.data-table th, .data-table td {{ border: 1px solid #cbd5e1; padding: .5rem; text-align: left; }}
svg {{ max-width: 100%; height: auto; margin: 1rem 0; }}
</style>
</head>
<body>
<h1>CashPilot AI financial report — {escape(format_month(period))}</h1>
<p>As of {escape(as_of_date)}. Generated from validated source CSVs; no Groq service is required.</p>
<p class="disclosure">Synthetic data | unaudited | human review required. This report is decision support, not accounting advice.</p>
<section><h2>Executive summary</h2><ul>{summary_html}</ul></section>
<section><h2>KPI table</h2>{_table(kpi_frame)}</section>
<section><h2>Revenue and collections</h2>{monthly_chart}</section>
<section><h2>Cash bridge</h2>{cash_chart}</section>
<section><h2>AR ranking</h2>{customer_chart}{_table(overdue_customers_display)}</section>
<section><h2>Profit proxy vs cash</h2>{_table(profit_cash)}</section>
<section><h2>Risks</h2><ul>
<li>Overdue receivables are {escape(format_inr(kpis['overdue']))} as of {escape(as_of_date)}.</li>
<li>Data does not establish why a balance is overdue or why a cash transaction occurred.</li>
</ul></section>
<section><h2>Questions for teams</h2><ul>
<li>Can the owners of the largest overdue balances confirm expected collection dates?</li>
<li>Can finance review the cash movement records and validate classifications?</li>
<li>Can finance reconcile the profit proxy with the accounting ledger?</li>
</ul></section>
<section><h2>Limitations</h2><ul>
<li>The profit proxy subtracts recorded direct bills, overhead bills and operating expenses; it is not audited profit.</li>
<li>Revenue is based on invoice dates; collections use receipt dates and are not interchangeable.</li>
<li>Cash movement categories do not establish business purpose or causation.</li>
<li>Results depend on the supplied data being complete and correctly classified.</li>
</ul></section>
<footer>Source files: customers.csv, invoices.csv, invoice_receipts.csv, vendors.csv, bills.csv, bill_payments.csv, cash_movements.csv, opening_balance.csv. Synthetic, unaudited and subject to human review.</footer>
</body></html>"""


def export_result_csv(result: Mapping[str, Any]) -> bytes:
    """Export a computed result table as UTF-8 with a spreadsheet-friendly BOM."""
    table = result.get("table", [])
    frame = pd.DataFrame(table)
    if "month" in frame.columns:
        frame["month"] = frame["month"].map(
            lambda value: format_month(value)
            if isinstance(value, str) and len(value) == 7
            else value
        )
    if "period" in frame.columns:
        frame["period"] = frame["period"].map(
            lambda value: format_month(value)
            if isinstance(value, str) and len(value) == 7
            else value
        )
    for column in frame.columns:
        if "percent" in column or column.endswith("_pct"):
            frame[column] = frame[column].map(
                lambda value: f"{float(value):.2f}%"
                if pd.notna(value)
                else ""
            )
        elif "days" not in column and pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = frame[column].map(format_inr)
    return frame.to_csv(index=False).encode("utf-8-sig")
