"""Offline tests for retry and failover behaviour."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from finsight.config import Settings
from finsight.llm import (
    AllProvidersFailedError,
    LLMClient,
    ProviderSpec,
    build_provider_chain,
)
from finsight.schemas import ChatMessage


class FakeTransientError(Exception):
    """Stands in for a rate-limit or timeout error."""


def make_response(text: str = "ok") -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
    )


class ScriptedCompletion:
    """Plays back scripted outcomes in order and records each call."""

    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


PROVIDERS = [ProviderSpec("groq", "groq/m1", "k1"), ProviderSpec("gemini", "gemini/m2", "k2")]
MESSAGES = [ChatMessage(role="user", content="ping")]


def make_client(fn: ScriptedCompletion, max_retries: int = 2) -> LLMClient:
    return LLMClient(
        PROVIDERS,
        max_retries=max_retries,
        wait_initial_s=0,
        completion_fn=fn,
        retry_on=(FakeTransientError,),
    )


def test_success_on_first_provider() -> None:
    fn = ScriptedCompletion([make_response("pong")])
    result = make_client(fn).complete(MESSAGES)
    assert result.text == "pong"
    assert result.provider == "groq"
    assert result.attempts == 1
    assert (result.prompt_tokens, result.completion_tokens) == (5, 3)
    assert len(fn.calls) == 1


def test_retries_transient_error_then_succeeds() -> None:
    fn = ScriptedCompletion([FakeTransientError(), FakeTransientError(), make_response()])
    result = make_client(fn, max_retries=3).complete(MESSAGES)
    assert result.provider == "groq"
    assert result.attempts == 3


def test_falls_back_after_retries_exhausted() -> None:
    fn = ScriptedCompletion([FakeTransientError(), FakeTransientError(), make_response()])
    result = make_client(fn, max_retries=2).complete(MESSAGES)
    assert result.provider == "gemini"
    assert [c["model"] for c in fn.calls] == ["groq/m1", "groq/m1", "gemini/m2"]


def test_non_transient_error_skips_retries() -> None:
    fn = ScriptedCompletion([ValueError("bad key"), make_response()])
    result = make_client(fn, max_retries=3).complete(MESSAGES)
    assert result.provider == "gemini"
    assert len(fn.calls) == 2


def test_all_providers_fail() -> None:
    fn = ScriptedCompletion([ValueError("a"), ValueError("b")])
    with pytest.raises(AllProvidersFailedError) as exc_info:
        make_client(fn).complete(MESSAGES)
    assert set(exc_info.value.failures) == {"groq", "gemini"}


def test_chain_always_ends_with_local_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    chain = build_provider_chain(Settings(_env_file=None))
    assert [p.name for p in chain] == ["ollama"]


def test_chain_order_with_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    settings = Settings(_env_file=None, groq_api_key=SecretStr("g"), gemini_api_key=SecretStr("m"))
    assert [p.name for p in build_provider_chain(settings)] == ["groq", "gemini", "ollama"]


def test_secrets_not_in_repr() -> None:
    assert "supersecret" not in repr(ProviderSpec("groq", "m", "supersecret"))
