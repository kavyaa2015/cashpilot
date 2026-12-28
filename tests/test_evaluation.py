import ast
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = ROOT / "evaluation"


def test_evaluation_has_thirty_own_questions_and_frozen_expectations():
    questions = json.loads(
        (EVALUATION_DIR / "questions.json").read_text(encoding="utf-8")
    )
    expected = json.loads(
        (EVALUATION_DIR / "expected.json").read_text(encoding="utf-8")
    )
    assert questions["source"] == "our_own"
    assert questions["official_questions_found"] is False
    assert len(questions["cases"]) == expected["case_count"] == 30
    assert len(expected["cases"]) == 30
    assert all(
        case["expected_intent"] and case["expected_answer"]["reference_answer"]
        for case in expected["cases"]
    )


def test_pre_run_expected_october_figures_are_derived_from_raw_csvs():
    expected = json.loads(
        (EVALUATION_DIR / "expected.json").read_text(encoding="utf-8")
    )
    cases = {case["id"]: case for case in expected["cases"]}
    assert cases["e01_oct_revenue"]["independent_expected_facts"][
        "revenue_2026_10"
    ] == 5250080.05
    assert cases["e16_cash_bridge"]["independent_expected_facts"][
        "net_cash_change_2026_10"
    ] == -1156971.16


def test_independent_expectation_generator_does_not_import_production_metrics():
    source = (EVALUATION_DIR / "prepare_expectations.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    imported_modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported_modules.add(node.module or "")
    assert "src.metrics" not in imported_modules
    assert "src.analyst" not in imported_modules


def test_evaluation_cases_cover_required_categories():
    expected = json.loads(
        (EVALUATION_DIR / "expected.json").read_text(encoding="utf-8")
    )
    cases = expected["cases"]
    operations = {case["expected_intent"]["operation"] for case in cases}
    statuses = {case["expected_intent"]["status"] for case in cases}
    questions = [case["question"].casefold() for case in cases]
    assert {"kpi", "compare", "trend", "rank", "breakdown", "aging", "cash_bridge"} <= operations
    assert {"clarify", "unsupported", "prohibited"} <= statuses
    assert any("only in the south" in question for question in questions)
    assert any("why did" in question for question in questions)
    assert any(case.get("expected_changed_fields") for case in cases)


def test_v3_new_cases_are_frozen_and_distinct_from_the_original_set():
    original = json.loads(
        (EVALUATION_DIR / "questions.json").read_text(encoding="utf-8")
    )
    questions = json.loads(
        (EVALUATION_DIR / "questions_v3_new.json").read_text(
            encoding="utf-8"
        )
    )
    expected = json.loads(
        (EVALUATION_DIR / "expected_v3_new.json").read_text(
            encoding="utf-8"
        )
    )
    normalize = lambda text: re.sub(
        r"[^a-z0-9]+",
        " ",
        text.casefold(),
    ).strip()
    original_questions = {
        normalize(case["question"]) for case in original["cases"]
    }
    new_questions = [case["question"] for case in questions["cases"]]

    assert questions["frozen_before_code_changes"] is True
    assert len(new_questions) == len(set(map(normalize, new_questions))) == 10
    assert not original_questions.intersection(map(normalize, new_questions))
    assert len(expected["cases"]) == 10
    assert all(
        case["expected_answer"]["reference_answer"]
        and case["independent_expected_facts"] is not None
        for case in expected["cases"]
    )
