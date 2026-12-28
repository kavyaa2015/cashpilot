"""Presentation-ready chart data derived from shared metric functions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape

import pandas as pd

from src.metrics import (
    build_cash_bridge,
    build_monthly_summary,
    get_kpi,
    rank_outstanding,
)
from src.formatting import format_month


MONTHLY_CHART_COLUMNS = {
    "invoiced_revenue_inr": "revenue",
    "customer_collections_inr": "collections",
}


def build_dashboard_charts(
    data: Mapping[str, pd.DataFrame],
    period: str = "2026-10",
    as_of_date: str = "2026-10-31",
    monthly_summary: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Build dashboard values and chart tables exclusively via metrics APIs."""
    monthly = monthly_summary if monthly_summary is not None else build_monthly_summary(data)
    series = monthly[["month", *MONTHLY_CHART_COLUMNS]].rename(
        columns=MONTHLY_CHART_COLUMNS
    )
    series["month"] = series["month"].map(format_month)
    bridge = build_cash_bridge(monthly, period, data)
    cash_bridge = pd.DataFrame(
        [{"category": key, "amount": value} for key, value in bridge.items()]
    )
    overdue_customers = rank_outstanding(
        data, as_of_date, "customer", 10, overdue_only=True
    )
    overdue_regions = rank_outstanding(
        data, as_of_date, "region", 10, overdue_only=True
    )

    kpis = {}
    for metric in ("revenue", "collections", "closing_cash", "operating_profit_proxy"):
        kpis[metric] = get_kpi(
            data,
            monthly,
            metric,
            period=period,
            as_of_date=as_of_date,
        )[0]
    kpis["overdue"] = get_kpi(
        data,
        monthly,
        "overdue",
        as_of_date=as_of_date,
    )[0]

    revenue = kpis["revenue"]
    summary = {
        "status": "ok",
        "operation": "kpi",
        "metric": "revenue",
        "facts": [
            {
                "id": f"revenue_{period.replace('-', '_')}",
                "value": revenue,
                "unit": "INR",
                "period": period,
            }
        ],
        "table": [{"month": period, "revenue": revenue}],
        "definition": "Invoice amounts by invoice_date.",
        "source_files": ["data/invoices.csv"],
        "period": period,
        "answer": f"Observed revenue for {period}: INR {revenue:,.2f}.",
    }

    return {
        "monthly_summary": monthly,
        "revenue_collections": series,
        "cash_bridge": cash_bridge,
        "overdue_by_customer": overdue_customers,
        "overdue_by_region": overdue_regions,
        "kpis": kpis,
        "october_summary": summary,
    }


def render_svg_line_chart(
    frame: pd.DataFrame,
    x_column: str,
    series_columns: Sequence[str],
    title: str,
) -> str:
    """Render a compact SVG chart; values are display-only, not recomputed metrics."""
    width, height = 760, 250
    left, top, plot_width, plot_height = 55, 35, 665, 165
    values = [
        float(value)
        for column in series_columns
        for value in frame[column].tolist()
    ]
    low, high = min(values), max(values)
    spread = high - low or 1.0
    colors = ("#1f77b4", "#e67e22", "#2a9d8f")
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(title)}">',
        f'<text x="{left}" y="22" font-size="16">{escape(title)}</text>',
        f'<text x="2" y="{top + 5}" font-size="10">INR {high:,.2f}</text>',
        f'<line x1="{left}" y1="{top + plot_height}" '
        f'x2="{left + plot_width}" y2="{top + plot_height}" stroke="#777"/>',
        f'<text x="2" y="{top + plot_height}" font-size="10">'
        f'INR {low:,.2f}</text>',
        f'<text x="{left}" y="{top + plot_height + 18}" font-size="10">'
        f'{escape(str(frame[x_column].iloc[0]))}</text>',
        f'<text x="{left + plot_width - 70}" y="{top + plot_height + 18}" '
        f'font-size="10">{escape(str(frame[x_column].iloc[-1]))}</text>',
    ]
    count = max(len(frame), 1)
    for series_index, column in enumerate(series_columns):
        points = []
        for index, value in enumerate(frame[column].tolist()):
            x = left + (plot_width * index / max(count - 1, 1))
            y = top + plot_height - ((float(value) - low) / spread * plot_height)
            points.append(f"{x:.1f},{y:.1f}")
        elements.append(
            f'<polyline fill="none" stroke="{colors[series_index % len(colors)]}" '
            f'stroke-width="2" points="{" ".join(points)}"/>'
        )
        elements.append(
            f'<text x="{left + series_index * 145}" y="{height - 12}" '
            f'fill="{colors[series_index % len(colors)]}" font-size="12">'
            f'{escape(column)}</text>'
        )
    elements.append("</svg>")
    return "".join(elements)


def render_svg_bar_chart(
    frame: pd.DataFrame,
    label_column: str,
    value_column: str,
    title: str,
) -> str:
    """Render a compact SVG bar chart without changing the supplied figures."""
    width = 760
    row_height = 27
    height = 48 + row_height * len(frame)
    max_value = max((abs(float(value)) for value in frame[value_column]), default=0) or 1
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(title)}">',
        f'<text x="8" y="20" font-size="16">{escape(title)}</text>',
    ]
    for index, (_, row) in enumerate(frame.iterrows()):
        y = 35 + row_height * index
        value = float(row[value_column])
        bar_width = 330 * abs(value) / max_value
        elements.extend(
            [
                f'<text x="8" y="{y + 15}" font-size="12">'
                f'{escape(str(row[label_column]))}</text>',
                f'<rect x="235" y="{y}" width="{bar_width:.1f}" '
                f'height="18" fill="#2878a0"/>',
                f'<text x="{245 + bar_width:.1f}" y="{y + 14}" font-size="12">'
                f'INR {value:,.2f}</text>',
            ]
        )
    elements.append("</svg>")
    return "".join(elements)
