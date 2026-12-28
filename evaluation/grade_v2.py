"""Re-grade saved Stage 8 first-run outputs without making any Groq calls."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = Path(__file__).resolve().parent
EXPECTED_PATH = EVALUATION_DIR / "expected.json"
V1_RESULTS_PATH = EVALUATION_DIR / "results_first_run.json"
V1_CSV_PATH = EVALUATION_DIR / "results_first_run.csv"
V2_JSON_PATH = EVALUATION_DIR / "results_v2.json"
V2_CSV_PATH = EVALUATION_DIR / "results_v2.csv"
DEFAULT_AS_OF_DATE = "2026-10-31"
NUMBER_PATTERN = re.compile(
    r"(?<![\w])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
)
YEAR_PATTERN = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
EXHAUSTIVE_CLAIM_PATTERN = re.compile(
    r"\b(?:data\s*set|dataset|data)\b.{0,60}\bcontains?\s+only\b"
    r"|\b(?:only|sole)\b.{0,50}\b(?:customer|vendor|entity|row|record|item)\b"
    r"|\blargest\s+by\s+default\b",
    re.IGNORECASE,
)


def _normalize_text(value: str) -> str:
    without_years = YEAR_PATTERN.sub(" ", value)
    return re.sub(r"[^a-z0-9]+", " ", without_years.casefold()).strip()


def _expand_periods(periods: list[dict[str, str]]) -> set[str]:
    months: set[str] = set()
    for period in periods:
        start_year, start_month = map(int, period["start"].split("-"))
        end_year, end_month = map(int, period["end"].split("-"))
        year, month = start_year, start_month
        while (year, month) <= (end_year, end_month):
            months.add(f"{year:04d}-{month:02d}")
            year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def _filters(intent: dict[str, Any]) -> dict[str, Any]:
    values = intent.get("filters") or {}
    return {
        "region": values.get("region"),
        "customer_id": values.get("customer_id"),
        "cost_type": values.get("cost_type"),
    }


def _periods_for_answer(
    expected: dict[str, Any],
    actual: dict[str, Any],
) -> list[str]:
    expected_months = _expand_periods(expected.get("periods", []))
    actual_months = _expand_periods(actual.get("periods", []))
    if expected_months != actual_months:
        return [
            "intent.periods: expected months "
            f"{sorted(expected_months)!r}, got {sorted(actual_months)!r}"
        ]
    return []


def _intent_issues(
    case: dict[str, Any],
    actual: dict[str, Any],
) -> list[str]:
    expected = case["expected_intent"]
    issues: list[str] = []
    expected_status = expected["status"]
    if actual.get("status") != expected_status:
        issues.append(
            f"intent.status: expected {expected_status!r}, got {actual.get('status')!r}"
        )

    if expected_status != "ok" or actual.get("status") != "ok":
        expected_filters = _filters(expected)
        actual_filters = _filters(actual)
        if any(value is not None for value in expected_filters.values()):
            if expected_filters != actual_filters:
                issues.append(
                    f"intent.filters: expected {expected_filters!r}, "
                    f"got {actual_filters!r}"
                )
        return issues

    for field in ("operation", "metric"):
        if actual.get(field) != expected.get(field):
            issues.append(
                f"intent.{field}: expected {expected.get(field)!r}, "
                f"got {actual.get(field)!r}"
            )

    if _filters(expected) != _filters(actual):
        issues.append(
            f"intent.filters: expected {_filters(expected)!r}, "
            f"got {_filters(actual)!r}"
        )

    operation = expected["operation"]
    if operation in {"kpi", "compare", "trend", "breakdown", "cash_bridge"}:
        issues.extend(_periods_for_answer(expected, actual))

    metric = expected.get("metric")
    is_balance = operation in {"rank", "aging"} or metric in {
        "outstanding",
        "overdue",
        "payables",
        "days_past_due",
    }
    if operation == "breakdown" and metric in {
        "outstanding",
        "overdue",
        "payables",
    }:
        is_balance = True
    if is_balance:
        expected_as_of = expected.get("as_of_date") or DEFAULT_AS_OF_DATE
        actual_as_of = actual.get("as_of_date") or DEFAULT_AS_OF_DATE
        if expected_as_of != actual_as_of:
            issues.append(
                f"intent.as_of_date: expected effective date {expected_as_of!r}, "
                f"got {actual_as_of!r}"
            )

    if operation in {"rank", "breakdown"} and actual.get("group_by") != expected.get("group_by"):
        issues.append(
            f"intent.group_by: expected {expected.get('group_by')!r}, "
            f"got {actual.get('group_by')!r}"
        )
    return issues


def _requested_fact_ids(case: dict[str, Any]) -> list[str]:
    answer_expectation = case["expected_answer"]
    if answer_expectation.get("require_top_rank"):
        return list(answer_expectation.get("independent_values", {}))[:1]
    return list(answer_expectation.get("required_fact_ids", []))


def _requested_row_count(case: dict[str, Any]) -> int | None:
    intent = case["expected_intent"]
    answer_expectation = case["expected_answer"]
    operation = intent["operation"]
    if operation in {"compare", "trend", "cash_bridge"}:
        return len(_expand_periods(intent.get("periods", [])))
    if operation == "breakdown":
        return len(answer_expectation.get("required_fact_ids", []))
    if operation == "rank":
        return len(_requested_fact_ids(case))
    if operation == "kpi":
        return 1
    return None


def _figure_issues(
    case: dict[str, Any],
    attempt: dict[str, Any],
) -> list[str]:
    computed = attempt.get("computed")
    expected_status = case["expected_answer"]["result_status"]
    if computed is None:
        return [f"answer.status: expected {expected_status!r}, no computed result"]

    issues: list[str] = []
    if computed.get("status") != expected_status:
        issues.append(
            f"answer.status: expected {expected_status!r}, "
            f"got {computed.get('status')!r}"
        )
        return issues

    if expected_status != "ok":
        return issues

    expected_facts = case.get("independent_expected_facts", {})
    expected_values = case["expected_answer"].get("independent_values", {})
    selected_ids = _requested_fact_ids(case)
    if not selected_ids:
        selected_ids = list(expected_values)
    actual_facts = {
        item["id"]: float(item["value"])
        for item in computed.get("facts", [])
    }
    for fact_id in selected_ids:
        expected_value = expected_values.get(
            fact_id,
            expected_facts.get(fact_id),
        )
        actual_value = actual_facts.get(fact_id)
        if expected_value is None:
            issues.append(f"figure.expectation_missing: {fact_id}")
        elif actual_value is None:
            issues.append(f"figure.missing: {fact_id}")
        elif abs(float(actual_value) - float(expected_value)) > 0.01:
            issues.append(
                f"figure.mismatch: {fact_id}, expected {expected_value!r}, "
                f"got {actual_value!r}"
            )

    table = computed.get("table")
    row_count = _requested_row_count(case)
    if row_count is not None:
        if case["expected_intent"]["operation"] == "kpi":
            actual_count = len(computed.get("facts", []))
        elif case["expected_intent"]["operation"] == "rank":
            actual_count = len(table) if isinstance(table, list) else 0
        else:
            actual_count = len(table) if isinstance(table, list) else 0
        exact_count = case["expected_intent"]["operation"] in {
            "compare",
            "trend",
            "cash_bridge",
            "breakdown",
            "kpi",
        }
        count_is_valid = actual_count == row_count if exact_count else actual_count >= row_count
        if not count_is_valid:
            comparator = "==" if exact_count else ">="
            issues.append(
                f"rows: expected {comparator} {row_count}, got {actual_count}"
            )

    if case["expected_intent"]["operation"] == "rank":
        expected_entity = case["expected_answer"].get("expected_entity")
        group_by = case["expected_intent"].get("group_by")
        if expected_entity and isinstance(table, list) and table:
            actual_entity = table[0].get(group_by)
            if _normalize_text(str(actual_entity)) != _normalize_text(expected_entity):
                issues.append(
                    f"rank.entity: expected {expected_entity!r}, got {actual_entity!r}"
                )
    return issues


def _number_tokens(text: str) -> list[float]:
    values = []
    for token in NUMBER_PATTERN.findall(text):
        is_percent = token.endswith("%")
        number = token[:-1] if is_percent else token
        try:
            values.append(float(number.replace(",", "")))
        except ValueError:
            continue
    return values


def _answer_issues(
    case: dict[str, Any],
    attempt: dict[str, Any],
) -> list[str]:
    text = attempt.get("answer") or ""
    issues: list[str] = []
    filters = _filters(case["expected_intent"])
    filter_words = {
        _normalize_text(str(value))
        for value in filters.values()
        if value is not None
    }
    answer_normalized = _normalize_text(text)
    for fragment in case["expected_answer"].get("must_include", []):
        normalized = _normalize_text(fragment)
        if not normalized or normalized in filter_words:
            continue
        if normalized not in answer_normalized:
            issues.append(f"answer.required_content: {fragment!r}")

    if case["expected_answer"]["result_status"] == "ok":
        available_numbers = _number_tokens(text)
        expected_values = case["expected_answer"].get("independent_values", {})
        for fact_id in _requested_fact_ids(case):
            expected_value = expected_values.get(fact_id)
            if expected_value is None:
                continue
            match_index = next(
                (
                    index
                    for index, value in enumerate(available_numbers)
                    if abs(value - float(expected_value)) <= 0.01
                ),
                None,
            )
            if match_index is None:
                issues.append(
                    f"answer.figure: {fact_id} value/sign {float(expected_value):,.2f} absent"
                )
            else:
                available_numbers.pop(match_index)

    if case["expected_intent"]["operation"] == "rank":
        expected_fact_count = len(case.get("independent_expected_facts", {}))
        computed = attempt.get("computed") or {}
        returned_count = len(computed.get("table", []))
        if returned_count < expected_fact_count and EXHAUSTIVE_CLAIM_PATTERN.search(text):
            issues.append(
                "unsupported_claim: narrative claims the dataset/entity set is "
                "exhaustive although the ranking result is truncated"
            )

    return issues


def _grade_case(
    case: dict[str, Any],
    first_attempt: dict[str, Any],
) -> dict[str, Any]:
    issues = _intent_issues(case, first_attempt["intent"])
    issues.extend(_figure_issues(case, first_attempt))
    issues.extend(_answer_issues(case, first_attempt))

    expected_sources = case["expected_answer"].get(
        "allowed_narrative_sources", []
    )
    if first_attempt.get("narrative_source") not in expected_sources:
        issues.append(
            "narrative_source: got "
            f"{first_attempt.get('narrative_source')!r}, expected one of "
            f"{expected_sources!r}"
        )

    content_pass = not issues
    v1_status = first_attempt.get("pass_fail")
    if v1_status == "rate_limited":
        v2_status = "rate_limited"
    else:
        v2_status = "pass" if content_pass else "fail"
    return {
        "id": case["id"],
        "question": case["question"],
        "v1_first_run_status": v1_status,
        "v2_status": v2_status,
        "content_pass": content_pass,
        "changed_from_fail_to_pass": v1_status == "fail" and v2_status == "pass",
        "intent": first_attempt["intent"],
        "intent_source": first_attempt.get("intent_source"),
        "answer": first_attempt.get("answer"),
        "narrative_source": first_attempt.get("narrative_source"),
        "elapsed_seconds": first_attempt.get("elapsed_seconds"),
        "issues": issues,
    }


def grade_saved_results() -> dict[str, Any]:
    expected_bytes = EXPECTED_PATH.read_bytes()
    results_bytes = V1_RESULTS_PATH.read_bytes()
    questions_bytes = (EVALUATION_DIR / "questions.json").read_bytes()
    csv_bytes = V1_CSV_PATH.read_bytes()
    expected = json.loads(expected_bytes)
    v1 = json.loads(results_bytes)
    expected_cases = {case["id"]: case for case in expected["cases"]}
    v1_cases = {case["id"]: case for case in v1["results"]}
    if len(expected_cases) != 30 or set(expected_cases) != set(v1_cases):
        raise ValueError("Saved v1 expectations and results are not a matching 30-case set.")
    if v1.get("expected_sha256") != hashlib.sha256(expected_bytes).hexdigest():
        raise ValueError("Saved v1 results do not reference the current frozen expectations.")

    cases = []
    for case_id, case in expected_cases.items():
        first_attempt = v1_cases[case_id]["attempts"][0]
        cases.append(_grade_case(case, first_attempt))

    counts = {
        status: sum(case["v2_status"] == status for case in cases)
        for status in ("pass", "fail", "rate_limited", "service_unavailable")
    }
    changed = [
        {
            "id": case["id"],
            "question": case["question"],
            "why": [
                issue
                for issue in _original_v1_failure_reasons(v1_cases[case["id"]])
                if issue
            ],
        }
        for case in cases
        if case["changed_from_fail_to_pass"]
    ]
    report = {
        "grader": "v2",
        "source": "Saved first attempts only; no Groq calls.",
        "v1_first_run_counts": v1["first_run_counts"],
        "v2_counts": counts,
        "v1_expected_sha256": hashlib.sha256(expected_bytes).hexdigest(),
        "v1_questions_sha256": hashlib.sha256(questions_bytes).hexdigest(),
        "v1_results_json_sha256": hashlib.sha256(results_bytes).hexdigest(),
        "v1_results_csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "case_count": len(cases),
        "changed_fail_to_pass": changed,
        "cases": cases,
    }
    V2_JSON_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with V2_CSV_PATH.open("w", newline="", encoding="utf-8-sig") as file:
        columns = (
            "id",
            "question",
            "v1_first_run_status",
            "v2_status",
            "changed_from_fail_to_pass",
            "intent_json",
            "intent_source",
            "answer",
            "narrative_source",
            "elapsed_seconds",
            "issues",
        )
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        for case in cases:
            writer.writerow(
                {
                    **case,
                    "intent_json": json.dumps(case["intent"], ensure_ascii=False),
                    "issues": "; ".join(case["issues"]),
                }
            )
    return report


def _original_v1_failure_reasons(case: dict[str, Any]) -> list[str]:
    return list(case.get("failure_causes", []))


if __name__ == "__main__":
    result = grade_saved_results()
    print("V1 first-run counts:", result["v1_first_run_counts"])
    print("V2 counts:", result["v2_counts"])
    print("Fail -> pass cases:")
    for case in result["changed_fail_to_pass"]:
        print(f"- {case['id']}: {case['question']}")
        print(f"  V1 checks: {'; '.join(case['why'])}")
    print(f"JSON: {V2_JSON_PATH}")
    print(f"CSV: {V2_CSV_PATH}")
