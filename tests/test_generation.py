
import pytest

import app.generation.answer_generator as generator_module
from app.generation.answer_generator import AnswerGenerator
from app.core.config import settings


class FakeResponse:
    def __init__(self, content):
        self.choices = [
            type(
                "Choice",
                (),
                {
                    "message": type(
                        "Message",
                        (),
                        {"content": content}
                    )()
                }
            )()
        ]


class FakeCompletions:
    def __init__(self, content):
        self.content = content
        self.last_request = None

    def create(self, **kwargs):
        self.last_request = kwargs
        return FakeResponse(self.content)


class FakeOpenAI:
    def __init__(self, api_key, base_url, timeout):
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.completions = FakeCompletions(
            "Probability is a mathematical framework. [S1]"
        )
        self.chat = type(
            "Chat",
            (),
            {"completions": self.completions}
        )()


@pytest.fixture
def fake_generator(monkeypatch):

    monkeypatch.setattr(
        settings,
        "apinex_api_key",
        "test-api-key"
    )

    monkeypatch.setattr(
        settings,
        "apinex_model",
        "test-model"
    )

    monkeypatch.setattr(
        generator_module,
        "OpenAI",
        FakeOpenAI
    )

    return AnswerGenerator()


def test_generator_initializes(fake_generator):

    assert fake_generator.model == "test-model"
    assert fake_generator.client.api_key == "test-api-key"


def test_generator_returns_answer(fake_generator):

    answer = fake_generator.generate(
        question="What is probability?",
        context="[S1]\nProbability is the study of uncertainty."
    )

    assert answer == (
        "Probability is a mathematical framework. [S1]"
    )


def test_generator_strips_whitespace(fake_generator):

    fake_generator.client.completions.content = (
        "  Answer with citation [S1].  \n"
    )

    answer = fake_generator.generate(
        question="What is probability?",
        context="[S1]\nProbability context."
    )

    assert answer == "Answer with citation [S1]."


def test_generator_uses_requested_language(fake_generator):

    fake_generator.generate(
        question="What is probability?",
        context="[S1]\nProbability context.",
        language="French"
    )

    request = fake_generator.client.completions.last_request

    user_prompt = request["messages"][1]["content"]

    assert "French" in user_prompt


def test_generator_uses_low_temperature(fake_generator):

    fake_generator.generate(
        question="What is probability?",
        context="[S1]\nProbability context."
    )

    request = fake_generator.client.completions.last_request

    assert request["temperature"] == 0.2


def test_generator_rejects_empty_response(
    fake_generator
):

    fake_generator.client.completions.content = None

    with pytest.raises(
        RuntimeError,
        match="empty answer"
    ):
        fake_generator.generate(
            question="What is probability?",
            context="[S1]\nProbability context."
        )


def test_generator_includes_context_in_prompt(fake_generator):

    context = (
        "[S1]\nProbability is the study of uncertainty."
    )

    fake_generator.generate(
        question="What is probability?",
        context=context
    )

    request = fake_generator.client.completions.last_request

    user_prompt = request["messages"][1]["content"]

    assert context in user_prompt
