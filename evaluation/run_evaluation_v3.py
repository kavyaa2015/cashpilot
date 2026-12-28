"""Run one frozen evaluation cohort in resumable live batches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.grade_v2 import _grade_case
from evaluation.run_evaluation import (
    PacedGroqClient,
    _execute_app_path,
    _is_rate_limit,
    _retry_delay,
)
from src.data import load_csv_data
from src.intents import IntentContract
from src.memory import SessionMemory


EVALUATION_DIR = ROOT / "evaluation"
OLD_EXPECTED_PATH = EVALUATION_DIR / "expected.json"
NEW_QUESTIONS_PATH = EVALUATION_DIR / "questions_v3_new.json"
NEW_EXPECTED_PATH = EVALUATION_DIR / "expected_v3_new.json"
RETRYABLE_STATUSES = {"rate_limited", "daily_limit"}
MAX_RATE_LIMIT_ATTEMPTS = 2
PRESERVED_PATHS = (
    EVALUATION_DIR / "questions.json",
    OLD_EXPECTED_PATH,
    EVALUATION_DIR / "results_first_run.json",
    EVALUATION_DIR / "results_first_run.csv",
    EVALUATION_DIR / "results_v2.json",
    EVALUATION_DIR / "results_v2.csv",
)


def _result_paths(
    cohort: str,
    evaluation_dir: Path = EVALUATION_DIR,
) -> tuple[Path, Path, Path]:
    stem = f"results_v3_{cohort}"
    return (
        evaluation_dir / f"{stem}.json",
        evaluation_dir / f"{stem}.csv",
        evaluation_dir / f"{stem}.progress.json",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_cases(
    cohort: str,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if cohort not in {"old", "new"}:
        raise ValueError(f"Unknown evaluation cohort: {cohort}")
    old_expected = json.loads(OLD_EXPECTED_PATH.read_text(encoding="utf-8"))
    old_cases = old_expected["cases"]
    hashes = {"old_expected_sha256": _sha256(OLD_EXPECTED_PATH)}
    if cohort == "old":
        if len(old_cases) != 30:
            raise ValueError(
                "The original frozen expectations must contain 30 cases."
            )
        return (
            [{**case, "cohort": "old"} for case in old_cases],
            hashes,
        )

    new_questions = json.loads(NEW_QUESTIONS_PATH.read_text(encoding="utf-8"))
    new_expected = json.loads(NEW_EXPECTED_PATH.read_text(encoding="utf-8"))
    if not new_questions.get("frozen_before_code_changes"):
        raise ValueError("The new question set is not marked as frozen.")
    if len(new_questions["cases"]) != 10 or len(new_expected["cases"]) != 10:
        raise ValueError(
            "The v3-new question set and expectations must contain 10 cases."
        )
    questions_by_id = {case["id"]: case for case in new_questions["cases"]}
    expected_by_id = {case["id"]: case for case in new_expected["cases"]}
    if set(questions_by_id) != set(expected_by_id):
        raise ValueError("New questions and frozen expectations do not match.")
    for case_id, question in questions_by_id.items():
        expected = expected_by_id[case_id]
        if question["question"] != expected["question"]:
            raise ValueError(f"Question text differs for {case_id}.")
        if question["expected_intent"] != expected["expected_intent"]:
            raise ValueError(f"Expected intent differs for {case_id}.")
        if question["expected_answer"] != {
            key: value
            for key, value in expected["expected_answer"].items()
            if key
            not in {
                "independent_values",
                "reference_answer",
                "allowed_narrative_sources",
            }
        }:
            raise ValueError(f"Expected answer contract differs for {case_id}.")

    new_cases = [
        {
            **case,
            "cohort": "new",
        }
        for case in new_expected["cases"]
    ]
    return new_cases, {
        **hashes,
        "new_questions_sha256": _sha256(NEW_QUESTIONS_PATH),
        "new_expected_sha256": _sha256(NEW_EXPECTED_PATH),
    }


def _is_daily_limit(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    body = getattr(exc, "body", None)
    message = " ".join(
        str(value)
        for value in (exc, body, getattr(response, "text", None))
        if value is not None
    ).casefold()
    return any(
        phrase in message
        for phrase in (
            "daily limit",
            "per day",
            "per-day",
            "daily quota",
            "requests per day",
            "tokens per day",
        )
    )


def _run_case(
    case: dict[str, Any],
    memory: Any,
    client: PacedGroqClient,
    data: dict,
    model: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    output = _execute_app_path(
        case["question"],
        memory,
        client,
        data,
        model,
    )
    elapsed = time.perf_counter() - started
    errors = output.pop("errors", [])
    daily_errors = [error for error in errors if _is_daily_limit(error)]
    rate_errors = [error for error in errors if _is_rate_limit(error)]
    if daily_errors:
        output["pass_fail"] = "daily_limit"
        output["failure_causes"] = [
            f"daily_limit:{type(error).__name__}"
            for error in daily_errors
        ]
    elif rate_errors:
        output["pass_fail"] = "rate_limited"
        output["failure_causes"] = [
            f"rate_limit:{type(error).__name__}" for error in rate_errors
        ]
        output["pause_seconds_before_retry"] = max(
            _retry_delay(error) for error in rate_errors
        )
    elif output["intent_source"] == "ai_unavailable":
        output["pass_fail"] = "service_unavailable"
        output["failure_causes"] = ["AI service unavailable"]
    else:
        graded = _grade_case(case, output)
        output["pass_fail"] = graded["v2_status"]
        output["failure_causes"] = graded["issues"]
    output["elapsed_seconds"] = round(elapsed, 3)
    return output


def _rebuild_memories(
    cases: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> dict[str, SessionMemory]:
    result_by_id = {result["id"]: result for result in results}
    memories: dict[str, SessionMemory] = {}
    for case in cases:
        result = result_by_id.get(case["id"])
        if result is None or result["final_status"] in RETRYABLE_STATUSES:
            continue
        valid_intent = None
        computed = result.get("computed")
        if (
            computed
            and computed.get("status") == "ok"
            and result["intent"].get("status") == "ok"
        ):
            valid_intent = IntentContract.model_validate(result["intent"])
        memory = memories.setdefault(case["session"], SessionMemory())
        memory.record(
            result["question"],
            result["answer"],
            valid_intent,
        )
    return memories


def _pending_cases(
    cases: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    result_by_id = {result["id"]: result for result in results}
    return [
        case
        for case in cases
        if case["id"] not in result_by_id
        or result_by_id[case["id"]]["final_status"] in RETRYABLE_STATUSES
    ]


def _save_checkpoint(
    path: Path,
    *,
    cohort: str,
    frozen_hashes: dict[str, str],
    run_started_at: str,
    results: list[dict[str, Any]],
    attempt_rows: list[dict[str, Any]],
) -> None:
    checkpoint = {
        "cohort": cohort,
        "frozen_input_sha256": frozen_hashes,
        "started_at": run_started_at,
        "results": results,
        "attempt_rows": attempt_rows,
    }
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(checkpoint, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _load_checkpoint(
    path: Path,
    *,
    cohort: str,
    cases: list[dict[str, Any]],
    frozen_hashes: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    if not path.exists():
        return [], [], datetime.now(timezone.utc).isoformat()
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    if checkpoint.get("cohort") != cohort:
        raise ValueError("The checkpoint belongs to a different cohort.")
    if checkpoint["frozen_input_sha256"] != frozen_hashes:
        raise ValueError("Frozen inputs changed since the checkpoint was saved.")
    case_ids = {case["id"] for case in cases}
    results = checkpoint["results"]
    if any(result["id"] not in case_ids for result in results):
        raise ValueError("The checkpoint contains cases outside this cohort.")
    return results, checkpoint["attempt_rows"], checkpoint["started_at"]


def _saved_case_count(
    cohort: str,
    evaluation_dir: Path = EVALUATION_DIR,
) -> int:
    result_path, _, checkpoint_path = _result_paths(cohort, evaluation_dir)
    saved_path = result_path if result_path.exists() else checkpoint_path
    if not saved_path.exists():
        return 0
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    return len({result["id"] for result in saved.get("results", [])})


def _execute_batch(
    cases: list[dict[str, Any]],
    results: list[dict[str, Any]],
    attempt_rows: list[dict[str, Any]],
    *,
    batch_size: int,
    checkpoint_path: Path,
    frozen_hashes: dict[str, str],
    run_started_at: str,
    client: Any,
    data: dict,
    model: str,
    sleeper=time.sleep,
) -> dict[str, Any]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least one.")

    result_by_id = {result["id"]: result for result in results}
    pending = _pending_cases(cases, results)
    selected = pending[:batch_size]
    memories = _rebuild_memories(cases, results)
    stop_reason = None
    processed = 0

    for case in selected:
        memory = memories.setdefault(case["session"], SessionMemory())
        previous = result_by_id.get(case["id"])
        previous_attempts = previous.get("attempts", []) if previous else []
        current_attempts = []

        for local_attempt in range(1, MAX_RATE_LIMIT_ATTEMPTS + 1):
            output = _run_case(case, memory, client, data, model)
            output["attempt"] = len(previous_attempts) + local_attempt
            output["cohort"] = case["cohort"]
            current_attempts.append(output)
            attempt_rows.append(
                {
                    "id": case["id"],
                    "cohort": case["cohort"],
                    "attempt": output["attempt"],
                    "question": case["question"],
                    "intent_json": json.dumps(
                        output["intent"],
                        ensure_ascii=False,
                    ),
                    "intent_source": output["intent_source"],
                    "answer": output["answer"],
                    "narrative_source": output["narrative_source"],
                    "rejection_reason": output.get("rejection_reason"),
                    "pass_fail": output["pass_fail"],
                    "elapsed_seconds": output["elapsed_seconds"],
                    "failure_causes": output["failure_causes"],
                    "pause_seconds_before_retry": output.get(
                        "pause_seconds_before_retry"
                    ),
                }
            )
            if output["pass_fail"] != "rate_limited":
                break
            if local_attempt < MAX_RATE_LIMIT_ATTEMPTS:
                delay = output["pause_seconds_before_retry"]
                print(f"Pausing {delay:.0f}s before retry.", flush=True)
                sleeper(delay)

        attempts = previous_attempts + current_attempts
        first_attempt = attempts[0]
        latest = attempts[-1]
        result_by_id[case["id"]] = {
            "id": case["id"],
            "cohort": case["cohort"],
            "question": case["question"],
            "first_run_status": first_attempt["pass_fail"],
            "final_status": latest["pass_fail"],
            "intent": latest["intent"],
            "intent_source": latest["intent_source"],
            "answer": latest["answer"],
            "computed": latest.get("computed"),
            "narrative_source": latest["narrative_source"],
            "rejection_reason": latest.get("rejection_reason"),
            "elapsed_seconds": latest["elapsed_seconds"],
            "failure_causes": latest.get("failure_causes", []),
            "attempts": attempts,
        }
        results = [
            result_by_id[item["id"]]
            for item in cases
            if item["id"] in result_by_id
        ]
        _save_checkpoint(
            checkpoint_path,
            cohort=case["cohort"],
            frozen_hashes=frozen_hashes,
            run_started_at=run_started_at,
            results=results,
            attempt_rows=attempt_rows,
        )
        processed += 1
        print(
            f"{case['cohort']}:{case['id']} -> {latest['pass_fail']}",
            flush=True,
        )
        if latest["pass_fail"] in RETRYABLE_STATUSES:
            stop_reason = latest["pass_fail"]
            break

    pending_after = _pending_cases(cases, results)
    return {
        "results": results,
        "attempt_rows": attempt_rows,
        "processed": processed,
        "remaining": len(pending_after),
        "complete": not pending_after,
        "stop_reason": stop_reason,
    }


def _write_final_results(
    json_path: Path,
    csv_path: Path,
    *,
    cohort: str,
    results: list[dict[str, Any]],
    attempt_rows: list[dict[str, Any]],
    run_started_at: str,
    frozen_hashes: dict[str, str],
    preserved_hashes: dict[str, str],
    model: str,
) -> dict[str, Any]:
    statuses = (
        "pass",
        "fail",
        "rate_limited",
        "daily_limit",
        "service_unavailable",
    )
    summary = {
        "started_at": run_started_at,
        "source": f"Frozen {cohort} cohort",
        "cohort": cohort,
        "model": model,
        "case_count": len(results),
        "frozen_input_sha256": frozen_hashes,
        "preserved_v1_v2_sha256": preserved_hashes,
        "counts": {
            status: sum(result["final_status"] == status for result in results)
            for status in statuses
        },
        "results": results,
        "attempt_rows": attempt_rows,
    }
    json_temp = json_path.with_name(json_path.name + ".tmp")
    json_temp.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    json_temp.replace(json_path)
    csv_temp = csv_path.with_name(csv_path.name + ".tmp")
    with csv_temp.open("w", newline="", encoding="utf-8-sig") as file:
        columns = (
            "id",
            "cohort",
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
                    "failure_causes": "; ".join(row["failure_causes"]),
                }
            )
    csv_temp.replace(csv_path)
    return summary


def run_evaluation_v3(
    cohort: str = "old",
    batch_size: int = 10,
) -> dict[str, Any]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least one.")
    cases, frozen_hashes = _load_cases(cohort)
    result_json, result_csv, checkpoint_path = _result_paths(cohort)
    if result_json.exists() or result_csv.exists():
        raise FileExistsError(
            f"The {cohort} cohort already has final v3 results."
        )

    preserved_before = {
        path.name: _sha256(path) for path in PRESERVED_PATHS
    }
    results, attempt_rows, run_started_at = _load_checkpoint(
        checkpoint_path,
        cohort=cohort,
        cases=cases,
        frozen_hashes=frozen_hashes,
    )
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured; no live run was made.")
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    data = load_csv_data(ROOT / "data")
    client = PacedGroqClient(Groq(api_key=api_key))
    batch = _execute_batch(
        cases,
        results,
        attempt_rows,
        batch_size=batch_size,
        checkpoint_path=checkpoint_path,
        frozen_hashes=frozen_hashes,
        run_started_at=run_started_at,
        client=client,
        data=data,
        model=model,
    )

    preserved_after = {
        path.name: _sha256(path) for path in PRESERVED_PATHS
    }
    if preserved_before != preserved_after:
        raise RuntimeError("An existing v1/v2 evaluation file changed during v3.")
    if batch["complete"]:
        summary = _write_final_results(
            result_json,
            result_csv,
            cohort=cohort,
            results=batch["results"],
            attempt_rows=batch["attempt_rows"],
            run_started_at=run_started_at,
            frozen_hashes=frozen_hashes,
            preserved_hashes=preserved_after,
            model=model,
        )
        checkpoint_path.unlink(missing_ok=True)
        checkpoint_path.with_name(checkpoint_path.name + ".tmp").unlink(
            missing_ok=True
        )
    else:
        summary = {
            "cohort": cohort,
            "batch_size": batch_size,
            "batch_processed": batch["processed"],
            "saved_case_count": _saved_case_count(cohort),
            "remaining_case_count": batch["remaining"],
            "complete": False,
            "stop_reason": batch["stop_reason"],
            "checkpoint": str(checkpoint_path),
        }
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort",
        choices=("old", "new"),
        default="old",
        help="Frozen case cohort to evaluate (default: old).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Maximum number of unfinished cases to process.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    report = run_evaluation_v3(args.cohort, args.batch_size)
    print(json.dumps(report, indent=2))
