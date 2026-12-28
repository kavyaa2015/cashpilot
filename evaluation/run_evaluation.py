"""Run frozen evaluation cases through the same Groq-to-answer path as app.py."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv
from groq import Groq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analyst import answer_contract_intent
from src.data import load_csv_data
from src.explanations import generate_grounded_narrative_result
from src.intents import IntentContract
from src.memory import SessionMemory, resolve_followup_intent


EXPECTED_PATH = Path(__file__).with_name("expected.json")
RESULTS_JSON = Path(__file__).with_name("results_first_run.json")
RESULTS_CSV = Path(__file__).with_name("results_first_run.csv")
MIN_REQUEST_INTERVAL_SECONDS = 2.5
MAX_ATTEMPTS = 3


def _is_rate_limit(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    status_code = getattr(exc, "status_code", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)
    name = type(exc).__name__.casefold()
    return status_code == 429 or "ratelimit" in name or "rate_limit" in name


def _retry_delay(exc: Exception) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {}) or {}
    retry_after = headers.get("retry-after") or headers.get("Retry-After")
    try:
        return min(max(float(retry_after), 5.0), 180.0)
    except (TypeError, ValueError):
        return 30.0


class _PacedCompletions:
    def __init__(self, client: Any):
        self._client = client
        self.last_request = 0.0
        self.errors: list[Exception] = []

    def create(self, **kwargs):
        elapsed = time.monotonic() - self.last_request
        if self.last_request and elapsed < MIN_REQUEST_INTERVAL_SECONDS:
            time.sleep(MIN_REQUEST_INTERVAL_SECONDS - elapsed)
        self.last_request = time.monotonic()
        try:
            return self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            self.errors.append(exc)
            raise


class PacedGroqClient:
    """Transparent Groq client proxy that paces calls and records API exceptions."""

    def __init__(self, client: Any):
        self.completions = _PacedCompletions(client)
        self.chat = SimpleNamespace(completions=self.completions)


def _intent_json(intent: IntentContract) -> dict[str, Any]:
    return intent.model_dump(mode="json")


def _intent_mismatches(
    expected: dict[str, Any],
    actual: dict[str, Any],
) -> list[str]:
    mismatches = []
    for key, expected_value in expected.items():
        if key == "clarification":
            continue
        if actual.get(key) != expected_value:
            mismatches.append(
                f"intent.{key}: expected {expected_value!r}, got {actual.get(key)!r}"
            )
    return mismatches


def _grade_result(
    case: dict[str, Any],
    intent_result,
    computed: dict[str, Any] | None,
    narrative,
) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if intent_result.source != "groq":
        failures.append(f"intent_source:{intent_result.source}")

    actual_intent = _intent_json(intent_result.intent)
    failures.extend(
        _intent_mismatches(case["expected_intent"], actual_intent)
    )
    expected_changed = case.get("expected_changed_fields")
    if expected_changed is not None and sorted(intent_result.changed_fields or []) != sorted(expected_changed):
        failures.append(
            "changed_fields: expected "
            f"{sorted(expected_changed)!r}, got "
            f"{sorted(intent_result.changed_fields or [])!r}"
        )

    if computed is None:
        failures.append("result_status: no computed result")
        return False, failures

    expectation = case["expected_answer"]
    if computed.get("status") != expectation["result_status"]:
        failures.append(
            f"result_status: expected {expectation['result_status']!r}, "
            f"got {computed.get('status')!r}"
        )

    expected_facts = case["independent_expected_facts"]
    actual_facts = {
        fact["id"]: float(fact["value"])
        for fact in computed.get("facts", [])
    }
    for fact_id, expected_value in expected_facts.items():
        actual_value = actual_facts.get(fact_id)
        if actual_value is None or abs(actual_value - float(expected_value)) > 0.01:
            failures.append(
                f"figure:{fact_id}: expected {expected_value!r}, got {actual_value!r}"
            )
    extra_facts = set(actual_facts) - set(expected_facts)
    missing_facts = set(expected_facts) - set(actual_facts)
    if extra_facts:
        failures.append(f"figure: unexpected fact IDs {sorted(extra_facts)!r}")
    if missing_facts:
        failures.append(f"figure: missing fact IDs {sorted(missing_facts)!r}")

    answer_text = narrative.text
    lower_answer = answer_text.casefold()
    for required in expectation.get("must_include", []):
        if required.casefold() not in lower_answer:
            failures.append(f"answer_text: missing {required!r}")
    if expectation["result_status"] == "ok":
        for fact_id, value in expectation.get("independent_values", {}).items():
            formatted = f"{float(value):,.2f}"
            if formatted not in answer_text:
                failures.append(
                    f"answer_text: missing expected figure {fact_id}={formatted}"
                )
    allowed_sources = expectation.get("allowed_narrative_sources", [])
    if narrative.source not in allowed_sources:
        failures.append(
            f"narrative_source: expected one of {allowed_sources!r}, "
            f"got {narrative.source!r}"
        )
    return not failures, failures


def _execute_app_path(
    question: str,
    memory: SessionMemory,
    client: PacedGroqClient,
    data: dict,
    model: str,
) -> dict[str, Any]:
    error_start = len(client.completions.errors)
    start = time.perf_counter()
    intent_result = resolve_followup_intent(
        client,
        question,
        memory,
        model=model,
    )
    computed = None
    if intent_result.source == "ai_unavailable":
        answer = intent_result.message or "AI service unavailable"
        narrative_source = "not generated"
        rejection_reason = intent_result.message
        valid_intent = None
        narrative = SimpleNamespace(text=answer, source=narrative_source)
    else:
        computed = answer_contract_intent(data, question, intent_result.intent)
        narrative = generate_grounded_narrative_result(
            client,
            question,
            computed,
            model=model,
        )
        answer = narrative.text
        narrative_source = narrative.source
        rejection_reason = narrative.rejection_reason
        valid_intent = (
            intent_result.intent
            if computed["status"] == "ok" and intent_result.intent.status == "ok"
            else None
        )
    memory.record(question, answer, valid_intent)
    elapsed = time.perf_counter() - start
    errors = client.completions.errors[error_start:]
    return {
        "intent": _intent_json(intent_result.intent),
        "intent_source": intent_result.source,
        "changed_fields": sorted(intent_result.changed_fields or []),
        "computed": computed,
        "answer": answer,
        "narrative_source": narrative_source,
        "rejection_reason": rejection_reason,
        "elapsed_seconds": round(elapsed, 3),
        "errors": errors,
    }


def run_evaluation() -> dict[str, Any]:
    if RESULTS_JSON.exists() or RESULTS_CSV.exists():
        raise FileExistsError(
            "First-run result files already exist. Refusing to overwrite "
            "the original evaluation results."
        )
    if not EXPECTED_PATH.exists():
        raise FileNotFoundError(
            "Freeze evaluation/expected.json before making any live calls."
        )

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured; no live run was made.")
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    expected_hash = hashlib.sha256(EXPECTED_PATH.read_bytes()).hexdigest()
    if expected["case_count"] != 30 or len(expected["cases"]) != 30:
        raise ValueError("The frozen evaluation must contain exactly 30 cases.")

    run_started_at = datetime.now(timezone.utc).isoformat()
    data = load_csv_data(ROOT / "data")
    client = PacedGroqClient(Groq(api_key=api_key))
    memories: dict[str, SessionMemory] = {}
    case_results: list[dict[str, Any]] = []
    attempt_rows: list[dict[str, Any]] = []

    for case_number, case in enumerate(expected["cases"], start=1):
        memory = memories.setdefault(case["session"], SessionMemory())
        first_run = None
        retry_results = []
        final_status = "service_unavailable"
        for attempt_number in range(1, MAX_ATTEMPTS + 1):
            output = _execute_app_path(
                case["question"],
                memory,
                client,
                data,
                model,
            )
            rate_errors = [
                error for error in output.pop("errors")
                if _is_rate_limit(error)
            ]
            if rate_errors:
                rate_description = ", ".join(
                    type(error).__name__ for error in rate_errors
                )
                attempt_status = "rate_limited"
                output["failure_causes"] = [f"rate_limit:{rate_description}"]
                output["pass_fail"] = attempt_status
                delay = max(_retry_delay(error) for error in rate_errors)
                output["pause_seconds_before_retry"] = delay
                output["attempt"] = attempt_number
                attempt_rows.append(
                    _attempt_row(case, output, attempt_status, attempt_number)
                )
                if first_run is None:
                    first_run = output.copy()
                retry_results.append(output.copy())
                print(
                    f"[{case_number:02d}/30] {case['id']}: rate limited; "
                    f"pausing {delay:.0f}s before retry {attempt_number + 1}.",
                    flush=True,
                )
                if attempt_number == MAX_ATTEMPTS:
                    final_status = "rate_limited"
                    break
                time.sleep(delay)
                continue

            passed, failures = _grade_result(
                case,
                SimpleNamespace(
                    source=output["intent_source"],
                    intent=IntentContract.model_validate(output["intent"]),
                    changed_fields=set(output["changed_fields"]),
                ),
                output["computed"],
                SimpleNamespace(
                    text=output["answer"],
                    source=output["narrative_source"],
                ),
            )
            if output["intent_source"] == "ai_unavailable":
                final_status = "service_unavailable"
            else:
                final_status = "pass" if passed else "fail"
            output["failure_causes"] = failures
            output["pass_fail"] = final_status
            output["attempt"] = attempt_number
            attempt_rows.append(_attempt_row(case, output, final_status, attempt_number))
            if first_run is None:
                first_run = output.copy()
            retry_results.append(output.copy())
            print(
                f"[{case_number:02d}/30] {case['id']}: {final_status} "
                f"({output['elapsed_seconds']:.2f}s)",
                flush=True,
            )
            break

        assert first_run is not None
        case_results.append(
            {
                "id": case["id"],
                "question": case["question"],
                "first_run_status": first_run["pass_fail"],
                "final_status": final_status,
                "intent": first_run["intent"],
                "intent_source": first_run["intent_source"],
                "answer": first_run["answer"],
                "narrative_source": first_run["narrative_source"],
                "rejection_reason": first_run.get("rejection_reason"),
                "elapsed_seconds": first_run["elapsed_seconds"],
                "failure_causes": first_run.get("failure_causes", []),
                "attempts": retry_results,
            }
        )

    summary = {
        "started_at": run_started_at,
        "source": expected["source"],
        "model": model,
        "expected_sha256": expected_hash,
        "case_count": len(case_results),
        "first_run_counts": {
            status: sum(case["first_run_status"] == status for case in case_results)
            for status in ("pass", "fail", "rate_limited", "service_unavailable")
        },
        "final_counts": {
            status: sum(case["final_status"] == status for case in case_results)
            for status in ("pass", "fail", "rate_limited", "service_unavailable")
        },
        "expectations_file": str(EXPECTED_PATH),
        "results": case_results,
        "attempt_rows": attempt_rows,
    }
    RESULTS_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    with RESULTS_CSV.open("w", newline="", encoding="utf-8-sig") as file:
        columns = (
            "id",
            "attempt",
            "question",
            "intent_json",
            "intent_source",
            "answer",
            "narrative_source",
            "rejection_reason",
            "pass_fail",
            "elapsed_seconds",
            "failure_causes",
            "pause_seconds_before_retry",
        )
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in attempt_rows:
            writer.writerow(
                {
                    **row,
                    "failure_causes": "; ".join(row.get("failure_causes", [])),
                }
            )
    return summary


def _attempt_row(
    case: dict[str, Any],
    output: dict[str, Any],
    status: str,
    attempt: int,
) -> dict[str, Any]:
    return {
        "id": case["id"],
        "attempt": attempt,
        "question": case["question"],
        "intent_json": json.dumps(output["intent"], ensure_ascii=False),
        "intent_source": output["intent_source"],
        "answer": output["answer"],
        "narrative_source": output["narrative_source"],
        "rejection_reason": output.get("rejection_reason"),
        "pass_fail": status,
        "elapsed_seconds": output["elapsed_seconds"],
        "failure_causes": output.get("failure_causes", []),
        "pause_seconds_before_retry": output.get("pause_seconds_before_retry"),
    }


if __name__ == "__main__":
    result = run_evaluation()
    print("\nFirst-run results:", result["first_run_counts"])
    print("Final results:", result["final_counts"])
    print(f"JSON: {RESULTS_JSON}")
    print(f"CSV: {RESULTS_CSV}")
