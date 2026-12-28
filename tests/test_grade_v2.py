import copy
import hashlib
import json

from evaluation.grade_v2 import (
    EVALUATION_DIR,
    _grade_case,
    _intent_issues,
    grade_saved_results,
)


EXPECTED_PATH = EVALUATION_DIR / "expected.json"
V1_PATH = EVALUATION_DIR / "results_first_run.json"


def _case_and_attempt(case_id):
    expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    v1 = json.loads(V1_PATH.read_text(encoding="utf-8"))
    case = next(item for item in expected["cases"] if item["id"] == case_id)
    saved = next(item for item in v1["results"] if item["id"] == case_id)
    return case, saved["attempts"][0]


def test_v2_accepts_yearless_answers_and_irrelevant_limit_defaults():
    case, attempt = _case_and_attempt("e01_oct_revenue")
    result = _grade_case(case, attempt)
    assert result["v2_status"] == "pass"
    assert result["changed_from_fail_to_pass"] is True


def test_v2_checks_only_requested_rank_rows_but_rejects_exhaustive_claims():
    case, attempt = _case_and_attempt("e21_followup_south_rank")
    result = _grade_case(case, attempt)
    assert result["v2_status"] == "fail"
    assert any("unsupported_claim" in issue for issue in result["issues"])


def test_v2_fails_missing_trend_rows_and_wrong_metric_routing():
    trend_case, trend_attempt = _case_and_attempt("e11_revenue_trend")
    trend = _grade_case(trend_case, trend_attempt)
    assert any(issue.startswith("rows:") for issue in trend["issues"])

    payables_case, payables_attempt = _case_and_attempt("e08_payables")
    payables = _grade_case(payables_case, payables_attempt)
    assert any(issue.startswith("intent.operation:") for issue in payables["issues"])
    assert any(issue.startswith("intent.metric:") for issue in payables["issues"])


def test_v2_fails_unsupported_causal_claims_and_keeps_rate_limit_separate():
    cash_case, cash_attempt = _case_and_attempt("e16_cash_bridge")
    cash = _grade_case(cash_case, cash_attempt)
    assert any("do not establish" in issue for issue in cash["issues"])

    rate_case, rate_attempt = _case_and_attempt("e10_compare_collections")
    rate = _grade_case(rate_case, rate_attempt)
    assert rate["v1_first_run_status"] == "rate_limited"
    assert rate["v2_status"] == "rate_limited"
    assert rate["content_pass"] is True


def test_v2_still_catches_wrong_filter_and_wrong_sign():
    filter_case, filter_attempt = _case_and_attempt("e22_followup_south_filter")
    wrong_filter = copy.deepcopy(filter_attempt["intent"])
    wrong_filter["filters"]["region"] = "East"
    filter_issues = _intent_issues(filter_case, wrong_filter)
    assert any(issue.startswith("intent.filters:") for issue in filter_issues)

    cash_case, cash_attempt = _case_and_attempt("e16_cash_bridge")
    wrong_sign = copy.deepcopy(cash_attempt)
    net = next(
        fact for fact in wrong_sign["computed"]["facts"]
        if fact["id"] == "net_cash_change_2026_10"
    )
    net["value"] = abs(net["value"])
    result = _grade_case(cash_case, wrong_sign)
    assert any("net_cash_change_2026_10" in issue for issue in result["issues"])

    wrong_answer_sign = copy.deepcopy(cash_attempt)
    wrong_answer_sign["answer"] = wrong_answer_sign["answer"].replace(
        "INR -1,156,971.16",
        "INR 1,156,971.16",
    )
    answer_result = _grade_case(cash_case, wrong_answer_sign)
    assert any("answer.figure" in issue for issue in answer_result["issues"])


def test_v2_does_not_change_any_v1_questions_expectations_or_results():
    paths = (
        EVALUATION_DIR / "questions.json",
        EXPECTED_PATH,
        V1_PATH,
        EVALUATION_DIR / "results_first_run.csv",
    )
    before = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    grade_saved_results()
    after = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    assert after == before
