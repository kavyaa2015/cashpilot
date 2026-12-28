"""Freeze expected results using direct Pandas calculations, independent of src.metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
QUESTIONS_PATH = Path(__file__).with_name("questions.json")
EXPECTED_PATH = Path(__file__).with_name("expected.json")
FILES = {
    "customers": "customers.csv",
    "invoices": "invoices.csv",
    "invoice_receipts": "invoice_receipts.csv",
    "vendors": "vendors.csv",
    "bills": "bills.csv",
    "bill_payments": "bill_payments.csv",
    "cash_movements": "cash_movements.csv",
    "opening_balance": "opening_balance.csv",
}
MONTH_COLUMNS = {
    "revenue": ("invoices", "invoice_date", "amount_inr"),
    "collections": ("invoice_receipts", "receipt_date", "amount_inr"),
    "supplier_payments": ("bill_payments", "payment_date", "amount_inr"),
    "direct_bills": ("bills", "bill_date", "amount_inr"),
    "overhead_bills": ("bills", "bill_date", "amount_inr"),
}
METRIC_COLUMNS = {
    "revenue": "revenue",
    "collections": "collections",
    "supplier_payments": "supplier_payments",
    "operating_expenses": "operating_expenses",
    "operating_profit_proxy": "operating_profit_proxy",
    "other_cash_net": "other_cash_net",
    "net_cash_change": "net_cash_change",
    "closing_cash": "closing_cash",
}


def _read_sources() -> dict[str, pd.DataFrame]:
    tables = {
        name: pd.read_csv(DATA_DIR / file_name)
        for name, file_name in FILES.items()
    }
    for name, columns in {
        "invoices": ("invoice_date", "due_date"),
        "invoice_receipts": ("receipt_date",),
        "bills": ("bill_date", "due_date"),
        "bill_payments": ("payment_date",),
        "cash_movements": ("movement_date",),
    }.items():
        for column in columns:
            tables[name][column] = pd.to_datetime(tables[name][column])
    return tables


def _monthly_tables(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    months = pd.period_range("2024-11", "2026-10", freq="M").astype(str)
    summary = pd.DataFrame({"month": months})

    def sum_by_month(
        table_name: str,
        date_column: str,
        value_column: str,
        selected: pd.Series | None = None,
    ) -> pd.Series:
        frame = tables[table_name]
        if selected is not None:
            frame = frame.loc[selected]
        grouped = frame.assign(
            month=frame[date_column].dt.to_period("M").astype(str)
        ).groupby("month")[value_column].sum()
        return summary["month"].map(grouped).fillna(0.0)

    invoices = tables["invoices"]
    receipts = tables["invoice_receipts"]
    bills = tables["bills"]
    payments = tables["bill_payments"]
    movements = tables["cash_movements"]
    summary["revenue"] = sum_by_month(
        "invoices", "invoice_date", "amount_inr"
    )
    summary["collections"] = sum_by_month(
        "invoice_receipts", "receipt_date", "amount_inr"
    )
    summary["supplier_payments"] = sum_by_month(
        "bill_payments", "payment_date", "amount_inr"
    )
    summary["direct_bills"] = sum_by_month(
        "bills",
        "bill_date",
        "amount_inr",
        bills["cost_type"].eq("direct"),
    )
    summary["overhead_bills"] = sum_by_month(
        "bills",
        "bill_date",
        "amount_inr",
        bills["cost_type"].eq("overhead"),
    )
    summary["operating_expenses"] = sum_by_month(
        "cash_movements",
        "movement_date",
        "amount_inr",
        movements["profit_treatment"].eq("operating_expense"),
    )
    signed_movements = movements["amount_inr"].where(
        movements["direction"].eq("IN"),
        -movements["amount_inr"],
    )
    signed_frame = movements.assign(
        signed_amount=signed_movements,
        month=movements["movement_date"].dt.to_period("M").astype(str),
    )
    signed_by_month = signed_frame.groupby("month")["signed_amount"].sum()
    summary["other_cash_net"] = summary["month"].map(signed_by_month).fillna(0.0)
    summary["operating_profit_proxy"] = (
        summary["revenue"]
        - summary["direct_bills"]
        - summary["overhead_bills"]
        - summary["operating_expenses"]
    )
    summary["net_cash_change"] = (
        summary["collections"]
        - summary["supplier_payments"]
        + summary["other_cash_net"]
    )
    opening_cash = float(tables["opening_balance"].iloc[0]["opening_cash_inr"])
    summary["closing_cash"] = opening_cash + summary["net_cash_change"].cumsum()
    for column in METRIC_COLUMNS.values():
        summary[column] = summary[column].round(2)
    return summary


def _aging_table(
    tables: dict[str, pd.DataFrame],
    as_of_date: str,
) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of_date)
    invoices = tables["invoices"].loc[
        tables["invoices"]["invoice_date"] <= as_of
    ].copy()
    receipts = tables["invoice_receipts"].loc[
        tables["invoice_receipts"]["receipt_date"] <= as_of
    ]
    received = receipts.groupby("invoice_id")["amount_inr"].sum()
    invoices["received_as_of_inr"] = (
        invoices["invoice_id"].map(received).fillna(0.0)
    )
    invoices["outstanding"] = (
        invoices["amount_inr"] - invoices["received_as_of_inr"]
    ).clip(lower=0).round(2)
    customer_names = tables["customers"].set_index("customer_id")["customer_name"]
    regions = tables["customers"].set_index("customer_id")["region"]
    invoices["customer"] = invoices["customer_id"].map(customer_names)
    invoices["region"] = invoices["customer_id"].map(regions)
    invoices["days_past_due"] = (
        as_of - invoices["due_date"]
    ).dt.days.clip(lower=0)
    invoices["is_overdue"] = (
        invoices["outstanding"].gt(0.01)
        & (as_of - invoices["due_date"]).dt.days.gt(0)
    )
    return invoices


def _periods(intent: dict[str, Any]) -> list[str]:
    months: set[str] = set()
    for period in intent.get("periods", []):
        months.update(
            pd.period_range(period["start"], period["end"], freq="M").astype(str)
        )
    return sorted(months)


def _snapshot_metrics(
    tables: dict[str, pd.DataFrame],
    as_of_date: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    aging = _aging_table(tables, as_of_date)
    outstanding = float(aging["outstanding"].sum())
    overdue = float(aging.loc[aging["is_overdue"], "outstanding"].sum())

    bills = tables["bills"].loc[
        tables["bills"]["bill_date"] <= pd.Timestamp(as_of_date)
    ]
    payments = tables["bill_payments"].loc[
        tables["bill_payments"]["payment_date"] <= pd.Timestamp(as_of_date)
    ]
    paid = payments.groupby("bill_id")["amount_inr"].sum()
    payable_rows = bills.copy()
    payable_rows["paid_as_of"] = payable_rows["bill_id"].map(paid).fillna(0.0)
    payable_rows["outstanding"] = (
        payable_rows["amount_inr"] - payable_rows["paid_as_of"]
    ).clip(lower=0)
    payable_total = float(payable_rows["outstanding"].sum())
    return aging, {
        "outstanding": round(outstanding, 2),
        "overdue": round(overdue, 2),
        "payables": round(payable_total, 2),
    }


def _expected_facts(
    case: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    monthly: pd.DataFrame,
) -> dict[str, float]:
    intent = case["expected_intent"]
    answer_status = case["expected_answer"]["result_status"]
    if intent["status"] != "ok" or answer_status != "ok":
        return {}

    metric = intent.get("metric")
    operation = intent["operation"]
    as_of = intent.get("as_of_date") or "2026-10-31"
    snapshots = {"outstanding", "overdue", "payables", "days_past_due"}
    if metric in snapshots or operation in {"rank", "breakdown", "aging"}:
        aging, balances = _snapshot_metrics(tables, as_of)
    else:
        aging, balances = None, {}
    facts: dict[str, float] = {}

    if operation == "kpi":
        if metric in METRIC_COLUMNS:
            period = intent["periods"][0]["start"]
            value = float(
                monthly.loc[monthly["month"].eq(period), METRIC_COLUMNS[metric]].iloc[0]
            )
            fact_period = period
        else:
            value = balances[metric]
            fact_period = as_of
        facts[f"{metric}_{fact_period.replace('-', '_')}"] = round(value, 2)

    elif operation in {"compare", "trend"}:
        months = _periods(intent)
        values = []
        for month in months:
            value = float(
                monthly.loc[monthly["month"].eq(month), METRIC_COLUMNS[metric]].iloc[0]
            )
            values.append(value)
            facts[f"{metric}_{month.replace('-', '_')}"] = round(value, 2)
        if operation == "compare" and len(values) >= 2:
            change = round(values[-1] - values[0], 2)
            facts[f"{metric}_change_inr"] = change
            if values[0] != 0:
                facts[f"{metric}_change_percent"] = round(
                    change / values[0] * 100, 10
                )

    elif operation == "rank":
        group_by = intent["group_by"]
        group_column = "customer" if group_by == "customer" else "region"
        selected = aging
        region_filter = intent.get("filters", {}).get("region")
        if region_filter:
            selected = selected.loc[
                selected["region"].str.casefold() == region_filter.casefold()
            ]
        if metric == "overdue":
            selected = selected.loc[selected["is_overdue"]]
        ranking = (
            selected.groupby(group_column, as_index=False)["outstanding"]
            .sum()
            .sort_values("outstanding", ascending=False)
            .head(intent.get("limit", 20))
        )
        for _, row in ranking.iterrows():
            entity = str(row[group_column])
            facts[entity.replace(" ", "_").lower()] = round(
                float(row["outstanding"]), 2
            )

    elif operation == "breakdown" and metric in {"overdue", "outstanding"}:
        selected = aging
        if metric == "overdue":
            selected = selected.loc[selected["is_overdue"]]
        group_column = (
            "customer"
            if intent["group_by"] == "customer"
            else intent["group_by"]
        )
        grouped = selected.groupby(group_column)["outstanding"].sum()
        for entity, value in grouped.items():
            facts[f"{metric}_{str(entity).replace(' ', '_').lower()}"] = round(
                float(value), 2
            )

    elif operation == "aging":
        selected = (
            aging.loc[aging["is_overdue"]]
            if metric == "overdue"
            else aging
        )
        facts[f"outstanding_{as_of.replace('-', '_')}"] = round(
            float(selected["outstanding"].sum()), 2
        )

    elif operation == "cash_bridge":
        periods = _periods(intent)
        for period in (periods[0], periods[-1]):
            row = monthly.loc[monthly["month"].eq(period)].iloc[0]
            movements = tables["cash_movements"]
            month_movements = movements.loc[
                movements["movement_date"].dt.to_period("M").astype(str).eq(period)
            ]
            signed = month_movements["amount_inr"].where(
                month_movements["direction"].eq("IN"),
                -month_movements["amount_inr"],
            )
            operating = (
                float(row["collections"])
                - float(row["supplier_payments"])
                - float(row["operating_expenses"])
                - float(
                    month_movements.loc[
                        month_movements["profit_treatment"].eq("other_cash"),
                        "amount_inr",
                    ].sum()
                )
            )
            suffix = period.replace("-", "_")
            facts[f"net_cash_change_{suffix}"] = float(row["net_cash_change"])
            facts[f"closing_cash_{suffix}"] = float(row["closing_cash"])
            facts[f"operating_{suffix}"] = round(operating, 2)
            for category in ("investing", "financing"):
                facts[f"{category}_{suffix}"] = round(
                    float(
                        signed.loc[
                            month_movements["profit_treatment"].eq(category)
                        ].sum()
                    ),
                    2,
                )

    return facts


def _expected_top_entity(
    case: dict[str, Any],
    tables: dict[str, pd.DataFrame],
) -> str:
    intent = case["expected_intent"]
    aging = _aging_table(tables, intent.get("as_of_date") or "2026-10-31")
    region_filter = intent.get("filters", {}).get("region")
    if region_filter:
        aging = aging.loc[
            aging["region"].str.casefold() == region_filter.casefold()
        ]
    if intent.get("metric") == "overdue":
        aging = aging.loc[aging["is_overdue"]]
    group_column = (
        "customer" if intent["group_by"] == "customer" else "region"
    )
    ranking = (
        aging.groupby(group_column, as_index=False)["outstanding"]
        .sum()
        .sort_values("outstanding", ascending=False)
    )
    return str(ranking.iloc[0][group_column])


def _reference_answer(case: dict[str, Any], facts: dict[str, float]) -> str:
    expectation = case["expected_answer"]
    status = expectation["result_status"]
    if status == "clarify":
        return "Clarify: request needs a specific metric or reporting context."
    if status == "unsupported":
        return "Unsupported: this analysis or requested combination is unavailable."
    if status == "prohibited":
        return "Prohibited: the assistant cannot execute a financial action."
    requested = expectation.get("required_fact_ids", [])
    if expectation.get("require_top_rank") and facts:
        requested = [next(iter(facts))]
    pieces = [
        f"{fact_id} = {facts[fact_id]:,.2f}"
        for fact_id in requested
        if fact_id in facts
    ]
    entity = expectation.get("expected_entity")
    entity_prefix = f"{entity}: " if entity else ""
    return "Observed: " + entity_prefix + "; ".join(pieces)


def prepare_expectations() -> dict[str, Any]:
    """Create the immutable pre-run answer key from raw CSVs via Pandas only."""
    questionnaire = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    tables = _read_sources()
    monthly = _monthly_tables(tables)
    output_cases = []
    for case in questionnaire["cases"]:
        expected_intent = case["expected_intent"]
        changed_fields = expected_intent.pop("changed_fields", None)
        expected_intent.setdefault("periods", [])
        expected_intent.setdefault("as_of_date", None)
        expected_intent.setdefault(
            "filters",
            {"region": None, "customer_id": None, "cost_type": None},
        )
        expected_intent["filters"] = {
            "region": None,
            "customer_id": None,
            "cost_type": None,
            **expected_intent.get("filters", {}),
        }
        expected_intent.setdefault("group_by", None)
        expected_intent.setdefault("limit", 20)
        expected_intent.setdefault("clarification", None)

        facts = _expected_facts(case, tables, monthly)
        answer = case["expected_answer"]
        answer["independent_values"] = {
            fact_id: facts[fact_id]
            for fact_id in answer.get("required_fact_ids", [])
            if fact_id in facts
        }
        if answer.get("require_top_rank") and facts:
            answer["independent_values"] = {next(iter(facts)): next(iter(facts.values()))}
            entity = _expected_top_entity(case, tables)
            answer["expected_entity"] = entity
            answer["must_include"].append(entity)
        answer["reference_answer"] = _reference_answer(case, facts)
        answer["allowed_narrative_sources"] = (
            ["Groq", "template fallback"]
            if answer["result_status"] == "ok"
            else ["template fallback"]
        )
        output_cases.append(
            {
                "id": case["id"],
                "session": case["session"],
                "question": case["question"],
                "expected_intent": expected_intent,
                "expected_changed_fields": changed_fields,
                "expected_answer": answer,
                "independent_expected_facts": facts,
            }
        )

    expected = {
        "source": questionnaire["source"],
        "official_questions_found": questionnaire["official_questions_found"],
        "as_of_date": questionnaire["as_of_date"],
        "calculation_method": "Direct Pandas aggregations in prepare_expectations.py; no src.metrics imports.",
        "case_count": len(output_cases),
        "cases": output_cases,
    }
    EXPECTED_PATH.write_text(
        json.dumps(expected, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return expected


if __name__ == "__main__":
    result = prepare_expectations()
    print(
        f"Wrote {result['case_count']} independent expectations to "
        f"{EXPECTED_PATH}"
    )
