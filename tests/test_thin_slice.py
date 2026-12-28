from pathlib import Path

from src.analyst import answer_revenue_question
from src.llm import identify_thin_slice_intent


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _MockMessage:
    content = (
        '{"operation":"kpi","metric":"revenue",'
        '"periods":[{"start":"2026-10","end":"2026-10"}],'
        '"as_of_date":null}'
    )


class _MockChoice:
    message = _MockMessage()


class _MockResponse:
    choices = [_MockChoice()]


class _MockGroqClient:
    def __init__(self):
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        assert kwargs["model"]
        assert kwargs["response_format"]["type"] == "json_object"
        return _MockResponse()


def test_groq_identifies_october_revenue_intent():
    intent = identify_thin_slice_intent(
        "What was October revenue?",
        client=_MockGroqClient(),
        model="openai/gpt-oss-20b",
    )

    assert intent["operation"] == "kpi"
    assert intent["metric"] == "revenue"
    assert intent["periods"] == [
        {"start": "2026-10", "end": "2026-10"}
    ]


def test_october_revenue_answer_is_computed_from_raw_csv():
    answer = answer_revenue_question(
        PROJECT_ROOT / "data",
        "What was October revenue?",
        client=_MockGroqClient(),
        model="openai/gpt-oss-20b",
    )

    assert "5,250,080.05" in answer
    assert "October 2026" in answer
