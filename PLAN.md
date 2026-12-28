# CashPilot AI: implementation plan for a coding agent

## 0. Rules (apply to every stage)

1. Python and Pandas do all arithmetic. The LLM only picks an approved operation and words the result.
2. No SQL or database. No execution of LLM-generated code. No LangChain, vector store or ML model.
3. Never edit the raw CSVs. Never commit API keys; read `GROQ_API_KEY` and `GROQ_MODEL` from the environment. Check Groq's current docs for a model with JSON output.
4. "Today" for the data is **2026-10-31**, not the system date. "This month" means October 2026.
5. Do not hardcode expected figures in `src/`. They belong only in tests.
6. If a test fails, fix the code. Never change an expected figure to make it pass.
7. Finish one stage, run all tests, commit, and stop for review.

## 1. Sources

- Briefs: the two PDFs in the project pack.
- Raw data (8): customers, invoices, invoice_receipts, vendors, bills, bill_payments, cash_movements, opening_balance.
- Reference only (2): monthly_financial_summary, receivables_aging_asof_2026-10-31. Use them in tests; the app computes from raw data.

Checked on the supplied data: row counts match the brief; no nulls, duplicate IDs, orphan keys, overpayments or payments dated before issue. No cash movement matches a bill payment on both date and amount.

The longer brief mentions a 30-question test CSV, `reference_metrics.json`, a starter notebook, a data dictionary and a prompt guide. **None are in the zip.** Ask the coordinator. Until then, write your own 30 questions.

## 2. Metric definitions (match the reference summary exactly)

| Metric | Definition |
|---|---|
| revenue | invoice amounts by invoice_date |
| collections | receipt amounts by receipt_date |
| supplier_payments | bill payment amounts by payment_date |
| operating_expenses | cash movements with profit_treatment = operating_expense |
| operating_profit_proxy | revenue − direct bills − overhead bills (by bill_date) − operating_expenses |
| other_cash_net | ALL cash movements, IN positive, OUT negative (already includes operating expenses) |
| net_cash_change | collections − supplier_payments + other_cash_net |
| closing_cash | opening cash + cumulative net_cash_change |
| outstanding | amount − receipts dated on or before the as-of date; only invoices issued by then |
| days_past_due | as-of date − due_date |
| overdue | outstanding > 0 and days_past_due > 0 |
| payables | same method as outstanding, using bills and bill payments |

Cash bridge groups: operating = collections − supplier payments − operating expenses − tax prepayment (`other_cash`); investing = `investing`; financing = `financing`.

Reference aging file: days_past_due is floored at 0 for invoices not yet due, and paid invoices still carry an age bucket. Floor at 0 for output, and total buckets only where outstanding > 0.

## 3. Golden figures (INR, for tests)

| Check | Expected |
|---|---|
| Revenue Oct 2026 / Sep 2026 | 5,250,080.05 / 4,988,908.45 |
| Collections Oct 2026 | 6,212,711.32 |
| Net cash change Oct 2026 | −1,156,971.16 |
| Closing cash Oct / Sep / Aug 2026 | 4,692,519.01 / 5,849,490.17 / 7,242,912.91 |
| Lowest month-end cash | 234,666.55 (Mar 2025) |
| Receivables at 31 Oct 2026 | 10,009,548.13 (47 open invoices) |
| Overdue receivables | 5,291,562.49 (24 invoices) |
| Overdue by region | East 1,637,338.19; North 1,437,104.06; South 1,232,946.33; West 984,173.91 |
| Top 3 overdue | SilverOak Properties 789,831.69; Keystone Automotive 789,688.57; Marigold Foods 691,168.42 |
| Payables / overdue payables | 1,212,472.84 / 208,195.77 |

**Headline case, Sep to Oct 2026.** Revenue rose by 261,171.60 while cash fell by 1,156,971.16. Weak collections were not the reason: October collections exceeded October revenue. Operating cash was about +34.4 lakh, offset by 39 lakh of equipment spend and 7 lakh of loan repayment. The app must reach this from the data.

**Aug to Oct 2026.** Investing outflows were 20 lakh, 16 lakh and 39 lakh, plus 7 lakh of loan repayment each month.

## 4. Structure

```
app.py
src/  data.py  metrics.py  intents.py  analyst.py  llm.py  memory.py  report.py  charts.py
tests/  evaluation/  data/  README.md  .env.example  requirements.txt
```

Split a file only when it becomes hard to read.

## 5. Stages (about 2 weeks)

| Stage | Days | Build | Done when |
|---|---|---|---|
| 1. Data | 1–2 | Load, type, validate; clear errors; quality report | Row counts and checks in section 1 pass; a broken test CSV gives a readable error |
| 2. Metrics | 3–4 | Functions for section 2, cash_bridge, aging, rankings | All 10 reference summary columns match for 24 months within 0.01; golden figures pass |
| 3. Thin slice | 5 | One question end to end: chat → intent → function → answer | "What was October revenue?" works in Streamlit |
| 4. Intents | 6–7 | Full schema, validation, clarification, refusals | Intent tests pass with a mocked LLM and a small live set |
| 5. Memory | 8 | Follow-ups and reset | "What about September?" then "Compare both" works |
| 6. Explanations | 9 | Grounded narrative | No unverified number can reach the screen |
| 7. Dashboard and report | 10–11 | UI, charts, export | Every item in section 8 works |
| 8. Evaluation | 12–13 | 30 questions, edge cases, failure review | Results file records each pass and failure |
| 9. Submission | 14 | README, transcripts, demo video | A fresh clone runs from the README |

## 6. Intent contract (validate with Pydantic)

```
status: ok | clarify | unsupported | prohibited
operation: kpi | trend | compare | rank | breakdown | aging | cash_bridge | summary
metric: one of section 2, or null
periods: list of {start: YYYY-MM, end: YYYY-MM}
as_of_date: date or null   (balances only)
filters: {region, customer_id, cost_type}
group_by: customer | region | service_line | cost_category | null
limit: 1–20
clarification: text or null
```

- Reject months outside 2024-11 to 2026-10.
- "Last three months" = Aug–Oct 2026.
- "Previous quarter": assume calendar quarters (Jul–Sep 2026) and say so.
- A region filter on company-wide cash is unsupported: cash movements have no region.
- "Which customer will default?" → unsupported; offer the overdue ranking instead.
- "Pay this vendor" → prohibited.
- For "why" questions, verify the premise before explaining.

## 7. Grounding and memory

- Each operation returns `facts` (id, value, unit, period), a table, the definition, source files and the filters used.
- The LLM writes text with placeholders such as `{rev_2026_10}` and no digits of its own. Code checks every placeholder and fills it in. On failure, show a plain template answer.
- Label text as **observed**, **possible explanation** or **to investigate**.
- Send only compact results to Groq, never whole CSVs.
- Memory holds the last 3 turns and last valid intent, per session. A follow-up changes only the fields it mentions. Provide a reset button.
- If Groq fails or times out, KPIs and charts must still work.

## 8. Dashboard and report

- Load the supplied CSVs or upload replacements; show file status, row counts and as-of date.
- KPI cards, revenue vs collections chart, cash bridge, overdue by customer and region.
- Chat with history; an expander showing intent, figures, definition and sources.
- HTML report: executive summary (10–20 lines), KPI table, charts, AR ranking, profit proxy vs cash, risks, questions for teams, limitations, as-of date.
- Export result CSVs. State that data is synthetic, figures are unaudited and decisions need human review.

## 9. How to drive the agent

Start with:

> Read PLAN.md and both briefs. Summarise your understanding and list any conflicts. Do not write code yet.

Then, for each stage:

> Implement stage N of PLAN.md only. Write the tests first, run them, show me the output, and stop.

Review each diff and run the tests yourself before moving on.
