import json

from src.intents import IntentContract
from src.memory import SessionMemory, resolve_followup_intent


def _intent(
    metric="revenue",
    operation="kpi",
    period="2026-10",
    region=None,
):
    return IntentContract.model_validate(
        {
            "status": "ok",
            "operation": operation,
            "metric": metric,
            "periods": (
                [{"start": period, "end": period}] if period else []
            ),
            "as_of_date": "2026-10-31" if metric == "overdue" else None,
            "filters": {
                "region": region,
                "customer_id": None,
                "cost_type": None,
            },
            "group_by": "customer" if metric == "overdue" else None,
            "limit": 10,
            "clarification": None,
        }
    )


class _Message:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Message(content)


class _Response:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class _MockClient:
    def __init__(self, *contents):
        self.contents = list(contents)
        self.chat = self
        self.completions = self
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _Response(self.contents.pop(0))


def _json(intent, changed_fields=()):
    payload = intent.model_dump(mode="json")
    payload["changed_fields"] = list(changed_fields)
    return json.dumps(payload)


def test_memory_keeps_three_turns_and_last_valid_intent():
    memory = SessionMemory()
    valid = _intent()
    memory.record("What was October revenue?", "Revenue was ...", valid)
    memory.record("unclear", "Which metric?", None)
    memory.record("refused", "Cannot pay vendors.", None)
    memory.record("another question", "Clarify.", None)

    assert len(memory.turns) == 3
    assert memory.last_valid_intent == valid


def test_failed_unclear_and_refused_turns_do_not_overwrite_intent():
    memory = SessionMemory()
    valid = _intent()
    memory.record("valid", "answer", valid)
    for status in ("clarify", "unsupported", "prohibited"):
        invalid = _intent()
        invalid.status = status
        memory.record(status, status, invalid)
        assert memory.last_valid_intent == valid
    memory.record("api failure", "AI service unavailable", None)
    assert memory.last_valid_intent == valid


def test_month_followup_changes_only_period():
    previous = _intent()
    candidate = _intent(period="2026-09")
    client = _MockClient(_json(candidate, ["periods"]))
    memory = SessionMemory(last_valid_intent=previous)

    resolved = resolve_followup_intent(
        client,
        "What about September?",
        memory,
    )

    assert resolved.intent.metric == "revenue"
    assert resolved.intent.operation == "kpi"
    assert resolved.intent.periods[0].start == "2026-09"
    assert resolved.changed_fields == {"periods"}


def test_comparison_followup_retains_both_periods():
    previous = _intent(period="2026-09")
    candidate = _intent(operation="compare", period="2026-09")
    candidate.periods.append(
        type(candidate.periods[0])(start="2026-10", end="2026-10")
    )
    client = _MockClient(_json(candidate, ["operation", "periods"]))
    memory = SessionMemory(last_valid_intent=previous)

    resolved = resolve_followup_intent(client, "Compare both", memory)

    assert resolved.intent.operation == "compare"
    assert {period.start for period in resolved.intent.periods} == {
        "2026-09",
        "2026-10",
    }


def test_region_followup_changes_only_region():
    previous = _intent(
        metric="overdue",
        operation="rank",
        period=None,
    )
    candidate = _intent(
        metric="overdue",
        operation="rank",
        period=None,
        region="South",
    )
    client = _MockClient(_json(candidate, ["filters.region"]))
    memory = SessionMemory(last_valid_intent=previous)

    resolved = resolve_followup_intent(
        client,
        "Only in the South",
        memory,
    )

    assert resolved.intent.metric == "overdue"
    assert resolved.intent.operation == "rank"
    assert resolved.intent.filters.region == "South"
    assert resolved.changed_fields == {"filters.region"}


def test_reset_clears_turns_and_valid_intent():
    memory = SessionMemory()
    memory.record("question", "answer", _intent())
    memory.reset()
    assert memory.turns == []
    assert memory.last_valid_intent is None


def test_no_prior_valid_intent_asks_clarification():
    memory = SessionMemory()
    candidate = IntentContract.model_validate(
        {
            "status": "clarify",
            "operation": "kpi",
            "metric": None,
            "periods": [],
            "as_of_date": None,
            "filters": {},
            "group_by": None,
            "limit": 20,
            "clarification": "Please specify a metric and period.",
        }
    )
    result = resolve_followup_intent(
        _MockClient(_json(candidate)),
        "What about September?",
        memory,
    )
    assert result.intent.status == "clarify"
    assert result.source == "groq"


def test_full_answer_after_region_followup_is_south_specific():
    from pathlib import Path

    from src.analyst import answer_contract_intent

    intent = _intent(
        metric="overdue",
        operation="rank",
        period=None,
        region="South",
    )
    intent.limit = 1
    result = answer_contract_intent(
        Path(__file__).resolve().parents[1] / "data",
        "Only in the South",
        intent,
    )
    assert result["status"] == "ok"
    assert result["filters"]["region"] == "South"
    assert result["table"][0]["customer"] == "SilverOak Properties"
    assert result["table"][0]["outstanding"] == 789831.69
    assert "in South" in result["answer"]
