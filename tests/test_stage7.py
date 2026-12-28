from pathlib import Path
from io import BytesIO

import pandas as pd
import pytest

from src.analyst import answer_contract_intent
from src.data import (
    load_csv_data,
    load_csv_data_from_uploads,
    load_uploads_or_keep,
)
from src.explanations import NarrativeResult, generate_grounded_narrative_result
from src.intents import IntentContract
from src.report import export_result_csv, generate_html_report
from src.charts import build_dashboard_charts


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def _uploads():
    return {
        path.name: path.read_bytes()
        for path in DATA_DIR.glob("*.csv")
        if path.name in {
            "customers.csv",
            "invoices.csv",
            "invoice_receipts.csv",
            "vendors.csv",
            "bills.csv",
            "bill_payments.csv",
            "cash_movements.csv",
            "opening_balance.csv",
        }
    }


def test_uploaded_raw_csvs_use_shared_validation_and_types():
    loaded = load_csv_data_from_uploads(_uploads())
    assert len(loaded["invoices"]) == 427
    assert pd.api.types.is_datetime64_any_dtype(
        loaded["invoices"]["invoice_date"]
    )


def test_chat_dispatcher_accepts_the_active_uploaded_data_mapping():
    data = load_csv_data_from_uploads(_uploads())
    intent = IntentContract.model_validate(
        {
            "status": "ok",
            "operation": "kpi",
            "metric": "revenue",
            "periods": [{"start": "2026-10", "end": "2026-10"}],
        }
    )
    answer = answer_contract_intent(data, "October revenue", intent)
    assert answer["status"] == "ok"
    assert answer["facts"][0]["value"] == pytest.approx(5250080.05, abs=0.01)


def test_invalid_upload_keeps_current_data():
    current = load_csv_data(DATA_DIR)
    uploads = _uploads()
    uploads["customers.csv"] = b"customer_id,customer_name\nC001,broken\n"

    active, error = load_uploads_or_keep(current, uploads)

    assert active is current
    assert "Missing required columns" in error


def test_dashboard_chart_data_uses_shared_metrics_and_covers_required_views():
    data = load_csv_data(DATA_DIR)
    charts = build_dashboard_charts(data, "2026-10", "2026-10-31")

    assert charts["revenue_collections"].shape[0] == 24
    assert charts["revenue_collections"]["month"].iloc[-1] == "October 2026"
    assert {"revenue", "collections"} <= set(
        charts["revenue_collections"].columns
    )
    assert {"operating", "investing", "financing"} <= set(
        charts["cash_bridge"]["category"]
    )
    assert charts["overdue_by_customer"].iloc[0]["outstanding"] > 0
    assert set(charts["overdue_by_region"]["region"]) == {
        "East",
        "North",
        "South",
        "West",
    }
    assert charts["kpis"]["revenue"] == pytest.approx(5250080.05, abs=0.01)
    assert charts["kpis"]["collections"] == pytest.approx(6212711.32, abs=0.01)
    assert charts["kpis"]["closing_cash"] == pytest.approx(4692519.01, abs=0.01)


def test_october_report_contains_every_required_section_and_utf8():
    data = load_csv_data(DATA_DIR)
    report = generate_html_report(data, "2026-10", "2026-10-31")

    for section in (
        "Executive summary",
        "KPI table",
        "Revenue and collections",
        "Cash bridge",
        "AR ranking",
        "Profit proxy vs cash",
        "Risks",
        "Questions for teams",
        "Limitations",
        "2026-10-31",
    ):
        assert section in report
    assert "INR 5,250,080.05" in report
    assert "October 2026" in report
    assert "<td>2026-10</td>" not in report
    summary_html = report.split("</section>", 1)[0]
    assert 10 <= summary_html.count("<li>") <= 20
    assert "synthetic" in report.lower()
    assert "unaudited" in report.lower()
    assert "<svg" in report
    assert "encoding" not in report.lower()
    report.encode("utf-8")


def test_report_uses_only_computed_data_and_is_available_without_groq():
    report = generate_html_report(load_csv_data(DATA_DIR))
    assert "CashPilot AI" in report
    assert "INR" in report


def test_result_csv_export_uses_supplied_result_table():
    content = export_result_csv(
        {
            "table": [
                {"month": "2026-10", "revenue": 5250080.05},
            ]
        }
    )
    frame = pd.read_csv(BytesIO(content), encoding="utf-8-sig")
    assert frame.iloc[0]["month"] == "October 2026"
    assert frame.iloc[0]["revenue"] == "INR 5,250,080.05"


def test_narrative_result_records_groq_or_fallback_reason():
    data = load_csv_data(DATA_DIR)
    charts = build_dashboard_charts(data, "2026-10", "2026-10-31")
    result = charts["october_summary"]

    client = None
    narrative = generate_grounded_narrative_result(
        client,
        "What was October revenue?",
        result,
    )

    assert isinstance(narrative, NarrativeResult)
    assert narrative.source == "template fallback"
    assert narrative.rejection_reason
    assert "5,250,080.05" in narrative.text


def test_narrative_rejects_digit_invention_with_a_recorded_reason(caplog):
    caplog.set_level("INFO", logger="src.explanations")

    class MockClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    class Message:
                        content = (
                            '{"observed":"revenue was 999","possible_explanation":'
                            '"data do not establish a cause","to_investigate":'
                            '"review records"}'
                        )

                    class Choice:
                        message = Message()

                    class Response:
                        choices = [Choice()]

                    return Response()

    data = load_csv_data(DATA_DIR)
    result = build_dashboard_charts(data)["october_summary"]
    narrative = generate_grounded_narrative_result(
        MockClient(),
        "What was October revenue?",
        result,
    )
    assert "Narrative source=template fallback" in caplog.text
    assert narrative.source == "template fallback"
    assert "ungrounded digit" in narrative.rejection_reason
    assert "999" not in narrative.text


def test_valid_groq_narrative_logs_groq_source_and_no_rejection(caplog):
    caplog.set_level("INFO", logger="src.explanations")

    class MockClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    class Message:
                        content = (
                            '{"observed":"revenue was INR {revenue_2026_10}",'
                            '"possible_explanation":"the facts do not establish '
                            'a cause","to_investigate":"review billing records"}'
                        )

                    class Choice:
                        message = Message()

                    class Response:
                        choices = [Choice()]

                    return Response()

    data = load_csv_data(DATA_DIR)
    result = build_dashboard_charts(data)["october_summary"]
    narrative = generate_grounded_narrative_result(
        MockClient(),
        "What was October revenue?",
        result,
    )
    assert narrative.source == "Groq"
    assert narrative.rejection_reason is None
    assert "Narrative source=Groq rejection_reason=none" in caplog.text
