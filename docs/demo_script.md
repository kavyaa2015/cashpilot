# CashPilot demo script

**Target length:** 4–6 minutes  
**Status:** Outline only. No example transcript or recording has been captured.

## Before the demo

1. Follow the setup steps in the [README](../README.md) and start the app.
2. Use the supplied synthetic CSVs and select **October 2026** as the
   reporting month.
3. If demonstrating chat, configure a working Groq API key. The dashboard and
   report can be shown without one.
4. Do not read out prepared answers. Describe the figures and text actually
   shown by the app during the capture.

## Walkthrough

### 1. Introduce the project

> This is CashPilot, a dashboard and conversational analyst over synthetic
> financial CSVs. Python calculates the figures; Groq is used for chat intent
> recognition and may phrase an explanation from those computed facts.

Point out the synthetic-data and human-review notice.

### 2. Show the dashboard

- Point out the active data source, file validation status, row counts, and
  October 31, 2026 as-of date in the sidebar.
- Show the KPI cards and revenue-versus-collections chart.
- Show the cash bridge and overdue-by-customer and overdue-by-region charts.
- Change the reporting month if useful, and note that chart and KPI values
  update from the selected period.

### 3. Ask grounded chat questions

Enter these prompts one at a time and let the app produce each response:

1. `What was October revenue?`
2. `Compare September and October revenue`
3. `Why did cash fall in October?`

For each response, open **Evidence and source**. Point out the intent source,
narrative source, computed facts, metric definition, and source files that are
available for that answer. Do not present an explanation as a proven cause
unless the underlying data establish it.

### 4. Show the report and exports

- Download the HTML report and monthly summary CSV.
- Open the report and point out its as-of date, KPI table, charts, and
  limitations.
- Note that report figures are calculated locally and do not require Groq.

### 5. Close with the limitations

> The supplied data are synthetic and unaudited. The app summarizes recorded
> activity; it cannot establish motives or unsupported causes. Treat the
> output as analysis support, not a substitute for checking source records
> and applying human judgment.

## Example transcripts

Add transcripts only after capturing real interactions in the app. Preserve
the actual question, on-screen answer, evidence source labels, and capture
date; do not replace them with expected or hand-written answers.

- Dashboard walkthrough: **to be added after capture.**
- Chat prompts and responses: **to be added after capture.**
- Report and export walkthrough: **to be added after capture.**
