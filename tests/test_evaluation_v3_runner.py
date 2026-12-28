import json
from pathlib import Path

import pytest

import evaluation.run_evaluation_v3 as runner
from src.intents import IntentContract


def _intent(month="2026-10", operation="kpi"):
    periods = (
        [{"start": month, "end": month}]
        if operation != "rank"
        else []
    )
    return IntentContract.model_validate(
        {
            "status": "ok",
            "operation": operation,
            "metric": "revenue" if operation != "rank" else "overdue",
            "periods": periods,
            "as_of_date": "2026-10-31" if operation == "rank" else None,
            "filters": {
                "region": None,
                "customer_id": None,
                "cost_type": None,
            },
            "group_by": "customer" if operation == "rank" else None,
            "limit": 1 if operation == "rank" else 20,
            "clarification": None,
        }
    )


def _case(case_id, question, session="single"):
    return {
        "id": case_id,
        "cohort": "old",
        "question": question,
        "session": session,
    }


def _output(case, status="pass", month="2026-10"):
    intent = _intent(month).model_dump(mode="json")
    computed_status = "ok" if status == "pass" else "clarify"
    return {
        "intent": intent,
        "intent_source": "groq",
        "changed_fields": [],
        "computed": {"status": computed_status},
        "answer": f"Observed: {case['question']}.",
        "narrative_source": "template fallback",
        "rejection_reason": None,
        "elapsed_seconds": 0.01,
        "pass_fail": status,
        "failure_causes": [],
    }


def _result(case, final_status, month="2026-10"):
    output = _output(case, final_status, month)
    return {
        "id": case["id"],
        "cohort": case["cohort"],
        "question": case["question"],
        "first_run_status": final_status,
        "final_status": final_status,
        "intent": output["intent"],
        "intent_source": output["intent_source"],
        "answer": output["answer"],
        "computed": output["computed"],
        "narrative_source": output["narrative_source"],
        "rejection_reason": None,
        "elapsed_seconds": 0.01,
        "failure_causes": [],
        "attempts": [output],
    }


def _run_batch(tmp_path, cases, saved=None, batch_size=10):
    results = saved or []
    checkpoint_path = tmp_path / "progress.json"
    return runner._execute_batch(
        cases,
        results,
        [],
        batch_size=batch_size,
        checkpoint_path=checkpoint_path,
        frozen_hashes={"expected": "frozen"},
        run_started_at="2026-12-28T00:00:00+00:00",
        client=object(),
        data={},
        model="offline-test",
        sleeper=lambda _delay: None,
    )


def test_saves_checkpoint_after_each_completed_case(monkeypatch, tmp_path):
    cases = [
        _case("e01", "October revenue"),
        _case("e02", "September revenue"),
    ]
    monkeypatch.setattr(
        runner,
        "_run_case",
        lambda case, memory, client, data, model: _output(case),
    )
    original_save = runner._save_checkpoint
    saved_counts = []

    def save_and_count(path, **kwargs):
        original_save(path, **kwargs)
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        saved_counts.append(len(checkpoint["results"]))

    monkeypatch.setattr(runner, "_save_checkpoint", save_and_count)

    batch = _run_batch(tmp_path, cases, batch_size=2)

    assert batch["processed"] == 2
    assert batch["complete"] is True
    assert saved_counts == [1, 2]


def test_skips_completed_cases_retries_rate_limited_and_rebuilds_followup_memory(
    monkeypatch,
    tmp_path,
):
    cases = [
        _case("e18", "What was October revenue?", "revenue_followup"),
        _case("e19", "What about September?", "revenue_followup"),
        _case("e20", "Compare both.", "revenue_followup"),
    ]
    saved = [
        _result(cases[0], "pass", "2026-10"),
        _result(cases[1], "pass", "2026-09"),
        _result(cases[2], "rate_limited"),
    ]
    seen = []

    def rerun(case, memory, client, data, model):
        seen.append(case["id"])
        assert [turn["user"] for turn in memory.turns] == [
            "What was October revenue?",
            "What about September?",
        ]
        assert memory.last_valid_intent.periods[0].start == "2026-09"
        output = _output(case, "pass", "2026-09")
        memory.record(
            case["question"],
            output["answer"],
            IntentContract.model_validate(output["intent"]),
        )
        return output

    monkeypatch.setattr(runner, "_run_case", rerun)

    batch = _run_batch(
        tmp_path,
        cases,
        saved=saved,
        batch_size=1,
    )

    assert seen == ["e20"]
    assert batch["results"][-1]["first_run_status"] == "rate_limited"
    assert batch["results"][-1]["final_status"] == "pass"
    assert len(batch["results"][-1]["attempts"]) == 2
    assert batch["complete"] is True


def test_daily_limit_saves_case_and_stops_batch(monkeypatch, tmp_path):
    cases = [
        _case("e01", "October revenue"),
        _case("e02", "September revenue"),
    ]
    seen = []

    def daily_limited(case, memory, client, data, model):
        seen.append(case["id"])
        output = _output(case, "daily_limit")
        output["failure_causes"] = ["daily_limit:RateLimitError"]
        return output

    monkeypatch.setattr(runner, "_run_case", daily_limited)

    batch = _run_batch(tmp_path, cases, batch_size=2)

    checkpoint = json.loads(
        (tmp_path / "progress.json").read_text(encoding="utf-8")
    )
    assert seen == ["e01"]
    assert batch["processed"] == 1
    assert batch["complete"] is False
    assert batch["stop_reason"] == "daily_limit"
    assert checkpoint["results"][0]["final_status"] == "daily_limit"


def test_run_case_classifies_daily_limit_without_a_live_client(monkeypatch):
    class RateLimitError(Exception):
        pass

    case = _case("e01", "October revenue")
    monkeypatch.setattr(
        runner,
        "_execute_app_path",
        lambda *args: {
            "intent": _intent().model_dump(mode="json"),
            "intent_source": "ai_unavailable",
            "computed": None,
            "answer": "AI service unavailable",
            "narrative_source": "not generated",
            "rejection_reason": "AI service unavailable",
            "errors": [RateLimitError("daily limit reached for requests per day")],
        },
    )

    output = runner._run_case(case, object(), object(), {}, "offline-test")

    assert output["pass_fail"] == "daily_limit"
    assert output["failure_causes"] == ["daily_limit:RateLimitError"]


def test_saved_case_count_counts_checkpoint_cases(tmp_path):
    result_path, _, checkpoint_path = runner._result_paths("old", tmp_path)
    checkpoint_path.write_text(
        json.dumps({"results": [{"id": "e01"}, {"id": "e02"}]}),
        encoding="utf-8",
    )

    assert not result_path.exists()
    assert runner._saved_case_count("old", tmp_path) == 2


def test_old_cohort_and_default_batch_arguments_are_offline():
    cases, _ = runner._load_cases("old")
    args = runner._parse_args(["--cohort", "old", "--batch-size", "10"])

    assert len(cases) == 30
    assert all(case["cohort"] == "old" for case in cases)
    assert args.cohort == "old"
    assert args.batch_size == 10


@pytest.mark.parametrize("batch_size", [0, -1])
def test_batch_rejects_nonpositive_size(batch_size):
    with pytest.raises(ValueError, match="at least one"):
        runner._execute_batch(
            [],
            [],
            [],
            batch_size=batch_size,
            checkpoint_path=Path("unused.json"),
            frozen_hashes={},
            run_started_at="",
            client=object(),
            data={},
            model="offline-test",
        )
