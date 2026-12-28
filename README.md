# CashPilot AI

CashPilot is a Streamlit dashboard and conversational analyst for the supplied
synthetic financial CSVs. Python and Pandas calculate financial figures.
Groq is used to interpret chat requests and may phrase explanations from
computed facts; it does not calculate the figures.

## Setup

Use Python 3.11 or another Python version compatible with the dependencies in
[`requirements.txt`](requirements.txt). From the project directory, create and
activate a virtual environment in PowerShell, then install the dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Groq is needed for chat intent recognition and optional narrative generation.
For local use, copy [`.env.example`](.env.example) to `.env` and replace the
API-key placeholder with your key. `.env` is ignored by Git; never commit
credentials. You can also set the variables in the process environment.

```powershell
Copy-Item .env.example .env
# Edit .env and replace the GROQ_API_KEY placeholder.
streamlit run app.py
```

The optional `GROQ_MODEL` setting can be added to `.env`; if omitted, the app
uses its configured default.

Without a Groq key, the dashboard and HTML report remain available, but chat
intent recognition is unavailable. The app reads the eight supplied CSVs from
`data\`. To replace them, upload a complete set of eight CSV files in the
sidebar and choose **Apply uploaded CSVs**. Uploads use the same validation as
the supplied files; a rejected upload leaves the active data unchanged.

Run the offline test suite from the project directory:

```powershell
python -m pytest -q
```

The app can download a monthly summary CSV and an HTML report. A generated
October 2026 sample report is available at
[`reports/cashpilot_october_2026.html`](reports/cashpilot_october_2026.html).

## Assumptions

- The supplied financial records are synthetic. The reporting as-of date is
  **October 31, 2026**; "today" in the analysis means that date, and "this
  month" means October 2026.
- The supported data cover November 2024 through October 2026. "Previous
  quarter" means the previous calendar quarter.
- Metrics are calculated from the raw CSVs according to the definitions in
  [PLAN.md, section 2](PLAN.md#2-metric-definitions-match-the-reference-summary-exactly).
  Reference summary files are for validation, not app calculations.
- Dashboard, chat answers, and report figures use the same metric functions.
  Chat can only answer supported operations and combinations; the evidence
  panel shows the intent, computed figures, definition, and source files when
  available.

## Limitations

- The supplied data are synthetic and unaudited. CashPilot is not an accounting
  system or a substitute for professional review. Check source records and use
  human judgment before making business decisions.
- The data describe recorded transactions, not the reasons or motives behind
  them. A "why" answer can describe observed changes and suggest what to
  investigate, but cannot establish an unsupported cause.
- Forecasting customer defaults and initiating payments or transfers are not
  supported. Region-filtered company-wide cash analysis is also unsupported
  because cash movements do not contain region information.
- Chat depends on the configured Groq service and its availability and quota.
  If the service is unavailable, the dashboard and report still calculate
  locally, but chat intent recognition cannot proceed.

## Evaluation status

The project brief refers to an official 30-question test set, but the official
questions were not supplied with the project files. We wrote our own 30
questions and froze their expectations; they are not an official benchmark.

The live v3 evaluation of the original 30-question cohort is **incomplete
because of Groq free-tier limits**. Any partial results are not a completed
evaluation, and **no score or pass rate should be reported as final**. The
separate set of 10 new questions is outside that original cohort and has not
been included in its run.

The v3 runner checkpoints progress so a manually started batch can resume.
Running the following command makes live Groq calls and may consume API quota:

```powershell
python evaluation\run_evaluation_v3.py --cohort old --batch-size 10
```

The evaluation runner and its saved outputs are for development review; they
do not establish production readiness. See the [demo script](docs/demo_script.md)
for a walkthrough outline. Example transcripts are **to be added** after
capturing real app interactions.

All figures are synthetic and unaudited; human review is required before
business decisions.
