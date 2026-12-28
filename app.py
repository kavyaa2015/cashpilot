"""CashPilot dashboard, grounded chat and offline report interface."""

from pathlib import Path
import os

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from src.analyst import answer_contract_intent
from src.charts import build_dashboard_charts
from src.data import (
    AS_OF_DATE,
    DATA_FILES,
    build_quality_report,
    load_csv_data,
    load_uploads_or_keep,
)
from src.explanations import generate_grounded_narrative_result
from src.formatting import format_date, format_inr, format_month
from src.memory import SessionMemory, resolve_followup_intent
from src.metrics import build_monthly_summary
from src.report import export_result_csv, generate_html_report


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

load_dotenv(PROJECT_ROOT / ".env")
groq_api_key = os.getenv("GROQ_API_KEY")
groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
groq_client = Groq(api_key=groq_api_key) if groq_api_key else None

st.set_page_config(
    page_title="CashPilot AI",
    page_icon="CP",
    layout="wide",
)


def _format_evidence_value(key: str, value):
    if isinstance(value, dict):
        return {name: _format_evidence_value(name, item) for name, item in value.items()}
    if isinstance(value, list):
        return [_format_evidence_value(key, item) for item in value]
    if isinstance(value, str) and len(value) == 7 and value[4] == "-":
        try:
            return format_month(value)
        except ValueError:
            return value
    if isinstance(value, str) and len(value) == 10 and value[4] == "-" and value[7] == "-":
        try:
            return format_date(value)
        except ValueError:
            return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "percent" in key or key.endswith("_pct"):
            return f"{float(value):.2f}%"
        if "days" in key or key == "limit":
            return str(int(value))
        return format_inr(float(value))
    return value


def _render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        evidence = message.get("evidence")
        if evidence:
            with st.expander("Evidence and source"):
                st.markdown(f"**Intent source:** {evidence.get('intent_source', '—')}")
                st.markdown(f"**Narrative source:** {evidence.get('narrative_source', '—')}")
                if evidence.get("rejection_reason"):
                    st.markdown(
                        f"**Narrative fallback reason:** {evidence['rejection_reason']}"
                    )
                if evidence.get("intent") is not None:
                    st.markdown("**Intent**")
                    st.json(_format_evidence_value("intent", evidence["intent"]))
                computed = evidence.get("computed")
                if computed:
                    facts = computed.get("facts", [])
                    st.markdown("**Figures**")
                    st.json(_format_evidence_value("facts", facts))
                    if computed.get("table"):
                        st.markdown("**Result table**")
                        st.dataframe(
                            pd.DataFrame(
                                _format_evidence_value(
                                    "table", computed["table"]
                                )
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                    if computed.get("result_scope"):
                        st.markdown("**Result scope**")
                        st.json(
                            _format_evidence_value(
                                "result_scope",
                                computed["result_scope"],
                            )
                        )
                    st.markdown(
                        f"**Definition:** {computed.get('definition') or 'Not applicable'}"
                    )
                    st.markdown(
                        "**Source files:** "
                        + (", ".join(computed.get("source_files", [])) or "None")
                    )


st.title("CashPilot AI")
st.caption("Synthetic financial data | unaudited | human review required")

if "active_data" not in st.session_state:
    st.session_state.active_data = load_csv_data(DATA_DIR)
    st.session_state.data_origin = "Supplied CSVs"
if "cashpilot_memory" not in st.session_state:
    st.session_state.cashpilot_memory = SessionMemory()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_computed" not in st.session_state:
    st.session_state.last_computed = None

data = st.session_state.active_data
quality = build_quality_report(data)

with st.sidebar:
    st.header("Data")
    st.caption(f"Active source: {st.session_state.data_origin}")
    st.caption(f"As of {AS_OF_DATE.strftime('%B %d, %Y')}")
    status_rows = [
        {
            "File": DATA_FILES[name],
            "Status": "Valid",
            "Rows": quality["files"][name]["rows"],
        }
        for name in DATA_FILES
    ]
    st.dataframe(pd.DataFrame(status_rows), hide_index=True, width="stretch")
    uploaded_files = st.file_uploader(
        "Upload a complete replacement set of 8 CSV files",
        type=["csv"],
        accept_multiple_files=True,
        key="cashpilot_csv_upload",
    )
    if st.button("Apply uploaded CSVs", disabled=not uploaded_files):
        upload_bytes = {
            item.name: item.getvalue()
            for item in uploaded_files
        }
        replacement, upload_error = load_uploads_or_keep(data, upload_bytes)
        if upload_error:
            st.error(f"Upload rejected. Current data is unchanged: {upload_error}")
        else:
            st.session_state.active_data = replacement
            st.session_state.data_origin = "Validated uploaded CSVs"
            st.success("All uploaded CSVs passed validation; data replaced.")
            st.rerun()
    st.divider()
    if st.button("Reset conversation"):
        st.session_state.cashpilot_memory.reset()
        st.session_state.messages.clear()
        st.session_state.last_computed = None
        st.rerun()

monthly = build_monthly_summary(data)
month_options = monthly["month"].tolist()
period = st.selectbox(
    "Reporting month",
    month_options,
    index=len(month_options) - 1,
    format_func=format_month,
)
dashboard = build_dashboard_charts(
    data,
    period,
    AS_OF_DATE.strftime("%Y-%m-%d"),
    monthly_summary=monthly,
)

kpi_columns = st.columns(5)
kpi_labels = (
    ("Revenue", "revenue"),
    ("Collections", "collections"),
    ("Closing cash", "closing_cash"),
    ("Operating profit proxy", "operating_profit_proxy"),
    ("Overdue receivables", "overdue"),
)
for column, (label, metric) in zip(kpi_columns, kpi_labels):
    column.metric(label, format_inr(dashboard["kpis"][metric]))

left, right = st.columns(2)
with left:
    st.subheader("Revenue vs collections")
    revenue_chart = (
        alt.Chart(dashboard["revenue_collections"])
        .transform_fold(["revenue", "collections"], as_=["Metric", "Amount"])
        .mark_line(point=True)
        .encode(
            x=alt.X("month:N", sort=None, title="Month"),
            y=alt.Y(
                "Amount:Q",
                title="INR",
                axis=alt.Axis(labelExpr="'INR ' + format(datum.value, ',.2f')"),
            ),
            color=alt.Color("Metric:N", title=""),
            tooltip=[
                alt.Tooltip("month:N", title="Month"),
                alt.Tooltip("Metric:N", title="Metric"),
                alt.Tooltip("Amount:Q", title="Amount (INR)", format=",.2f"),
            ],
        )
    )
    st.altair_chart(revenue_chart, width="stretch")
with right:
    st.subheader(f"Cash bridge — {format_month(period)}")
    cash_chart = (
        alt.Chart(dashboard["cash_bridge"])
        .mark_bar()
        .encode(
            x=alt.X("category:N", title="Category"),
            y=alt.Y(
                "amount:Q",
                title="INR",
                axis=alt.Axis(labelExpr="'INR ' + format(datum.value, ',.2f')"),
            ),
            tooltip=[
                alt.Tooltip("category:N", title="Category"),
                alt.Tooltip("amount:Q", title="Amount (INR)", format=",.2f"),
            ],
        )
    )
    st.altair_chart(cash_chart, width="stretch")

left, right = st.columns(2)
with left:
    st.subheader("Overdue by customer")
    customer_chart = (
        alt.Chart(dashboard["overdue_by_customer"])
        .mark_bar()
        .encode(
            x=alt.X("outstanding:Q", title="INR", axis=alt.Axis(labelExpr="'INR ' + format(datum.value, ',.2f')")),
            y=alt.Y("customer:N", sort="-x", title="Customer"),
            tooltip=[
                alt.Tooltip("customer:N", title="Customer"),
                alt.Tooltip("outstanding:Q", title="Overdue (INR)", format=",.2f"),
            ],
        )
    )
    st.altair_chart(customer_chart, width="stretch")
with right:
    st.subheader("Overdue by region")
    region_chart = (
        alt.Chart(dashboard["overdue_by_region"])
        .mark_bar()
        .encode(
            x=alt.X("outstanding:Q", title="INR", axis=alt.Axis(labelExpr="'INR ' + format(datum.value, ',.2f')")),
            y=alt.Y("region:N", sort="-x", title="Region"),
            tooltip=[
                alt.Tooltip("region:N", title="Region"),
                alt.Tooltip("outstanding:Q", title="Overdue (INR)", format=",.2f"),
            ],
        )
    )
    st.altair_chart(region_chart, width="stretch")

st.download_button(
    "Download monthly summary CSV",
    data=export_result_csv(
        {"table": dashboard["monthly_summary"].to_dict(orient="records")}
    ),
    file_name="cashpilot_monthly_summary.csv",
    mime="text/csv",
)
report_html = generate_html_report(data, period, AS_OF_DATE.strftime("%Y-%m-%d"))
st.download_button(
    "Download HTML report",
    data=report_html.encode("utf-8"),
    file_name=f"cashpilot_{period}_report.html",
    mime="text/html",
)

st.header("Ask CashPilot")
for message in st.session_state.messages:
    _render_message(message)

question = st.chat_input("Ask a financial question")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    _render_message({"role": "user", "content": question})

    with st.chat_message("assistant"):
        with st.spinner("Calculating from validated CSV data..."):
            intent_result = resolve_followup_intent(
                groq_client,
                question,
                st.session_state.cashpilot_memory,
                model=groq_model,
            )
            evidence = {
                "intent_source": intent_result.source,
                "intent": (
                    intent_result.intent.model_dump(mode="json")
                    if intent_result.intent
                    else None
                ),
            }
            if intent_result.source == "ai_unavailable":
                answer = intent_result.message
                valid_intent = None
                evidence.update(
                    {
                        "narrative_source": "not generated",
                        "rejection_reason": intent_result.message,
                    }
                )
            else:
                computed = answer_contract_intent(
                    data,
                    question,
                    intent_result.intent,
                )
                narrative = generate_grounded_narrative_result(
                    groq_client,
                    question,
                    computed,
                    model=groq_model,
                )
                answer = narrative.text
                evidence.update(
                    {
                        "computed": computed,
                        "narrative_source": narrative.source,
                        "rejection_reason": narrative.rejection_reason,
                    }
                )
                valid_intent = (
                    intent_result.intent
                    if computed["status"] == "ok"
                    and intent_result.intent.status == "ok"
                    else None
                )
        st.markdown(answer)
        with st.expander("Evidence and source"):
            st.markdown(f"**Intent source:** {evidence['intent_source']}")
            st.markdown(f"**Narrative source:** {evidence['narrative_source']}")
            if evidence.get("rejection_reason"):
                st.markdown(f"**Narrative fallback reason:** {evidence['rejection_reason']}")
            if evidence.get("intent"):
                st.markdown("**Intent**")
                st.json(_format_evidence_value("intent", evidence["intent"]))
            if evidence.get("computed"):
                st.markdown("**Figures**")
                st.json(
                    _format_evidence_value("facts", evidence["computed"]["facts"])
                )
                if evidence["computed"]["table"]:
                    st.dataframe(
                        pd.DataFrame(
                            _format_evidence_value(
                                "table", evidence["computed"]["table"]
                            )
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                if evidence["computed"].get("result_scope"):
                    st.markdown("**Result scope**")
                    st.json(
                        _format_evidence_value(
                            "result_scope",
                            evidence["computed"]["result_scope"],
                        )
                    )
                st.markdown(
                    f"**Definition:** {evidence['computed']['definition'] or 'Not applicable'}"
                )
                st.markdown(
                    "**Source files:** "
                    + (", ".join(evidence["computed"]["source_files"]) or "None")
                )

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "evidence": evidence}
    )
    st.session_state.last_computed = evidence.get("computed")
    st.session_state.cashpilot_memory.record(
        question,
        answer,
        valid_intent,
    )

if st.session_state.last_computed:
    st.download_button(
        "Download last answer as CSV",
        data=export_result_csv(st.session_state.last_computed),
        file_name="cashpilot_answer.csv",
        mime="text/csv",
    )
