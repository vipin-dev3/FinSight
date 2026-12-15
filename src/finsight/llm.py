"""LLM gateway: retries transient errors, then fails over across providers."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import litellm
import litellm.exceptions
from tenacity import (
    Retrying,
    before_sleep_log,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from finsight.config import Settings, get_settings
from finsight.schemas import ChatMessage, LLMResult

logger = logging.getLogger(__name__)

#: Errors worth retrying on the *same* provider.
TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    litellm.exceptions.RateLimitError,
    litellm.exceptions.APIConnectionError,
    litellm.exceptions.Timeout,
    litellm.exceptions.ServiceUnavailableError,
    litellm.exceptions.InternalServerError,
)


@dataclass(frozen=True)
class ProviderSpec:
    """One entry in the failover chain."""

    name: str
    model: str
    api_key: str | None = field(default=None, repr=False)  # repr=False: never log secrets
    api_base: str | None = None


class AllProvidersFailedError(RuntimeError):
    """Raised when every provider in the chain has failed."""

    def __init__(self, failures: dict[str, str]) -> None:
        self.failures = failures
        detail = "; ".join(f"{name}: {err}" for name, err in failures.items())
        super().__init__(f"All LLM providers failed. {detail}")


def build_provider_chain(settings: Settings) -> list[ProviderSpec]:
    """Build the failover order: Groq, then Gemini, then local Ollama (always last)."""
    chain: list[ProviderSpec] = []
    if settings.groq_api_key:
        chain.append(
            ProviderSpec("groq", settings.groq_model, settings.groq_api_key.get_secret_value())
        )
    if settings.gemini_api_key:
        chain.append(
            ProviderSpec(
                "gemini", settings.gemini_model, settings.gemini_api_key.get_secret_value()
            )
        )
    chain.append(ProviderSpec("ollama", settings.ollama_model, api_base=settings.ollama_base_url))
    return chain


class LLMClient:
    """Calls providers in order with per-provider retries and exponential backoff."""

    def __init__(
        self,
        providers: Sequence[ProviderSpec],
        *,
        max_retries: int = 3,
        timeout_s: float = 30.0,
        wait_initial_s: float = 1.0,
        completion_fn: Callable[..., Any] | None = None,
        retry_on: tuple[type[BaseException], ...] = TRANSIENT_ERRORS,
    ) -> None:
        """Create a client.

        Args:
            providers: Failover chain, tried in order.
            max_retries: Max attempts per provider (including the first).
            timeout_s: Per-request timeout.
            wait_initial_s: Initial backoff; doubles each retry. Use 0 in tests.
            completion_fn: Injectable replacement for ``litellm.completion``.
            retry_on: Exception types treated as transient.
        """
        if not providers:
            raise ValueError("At least one provider is required.")
        self._providers = list(providers)
        self._max_retries = max_retries
        self._timeout_s = timeout_s
        self._wait_initial_s = wait_initial_s
        self._completion_fn = completion_fn or litellm.completion
        self._retry_on = retry_on

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResult:
        """Return a completion from the first provider that succeeds.

        Raises:
            AllProvidersFailedError: If every provider fails.
        """
        payload = [m.model_dump() for m in messages]
        failures: dict[str, str] = {}
        for provider in self._providers:
            try:
                return self._call_provider(provider, payload, temperature, max_tokens)
            except Exception as exc:  # non-transient errors also trigger failover
                failures[provider.name] = f"{type(exc).__name__}: {exc}"
                logger.warning("Provider %s failed (%s); trying next.", provider.name, exc)
        raise AllProvidersFailedError(failures)

    def _call_provider(
        self,
        provider: ProviderSpec,
        payload: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResult:
        retrying = Retrying(
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential_jitter(
                multiplier=self._wait_initial_s,
                max=10.0,
                jitter=min(1.0, self._wait_initial_s),
            ),
            retry=retry_if_exception_type(self._retry_on),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        )
        kwargs: dict[str, Any] = {
            "model": provider.model,
            "messages": payload,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": self._timeout_s,
        }
        if provider.api_key:
            kwargs["api_key"] = provider.api_key
        if provider.api_base:
            kwargs["api_base"] = provider.api_base

        start = time.perf_counter()
        raw = retrying(self._completion_fn, **kwargs)
        latency = time.perf_counter() - start  # includes backoff sleeps

        usage = getattr(raw, "usage", None)
        return LLMResult(
            text=raw.choices[0].message.content or "",
            provider=provider.name,
            model=provider.model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=latency,
            attempts=int(retrying.statistics.get("attempt_number", 1)),
        )


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    """Build an :class:`LLMClient` from application settings."""
    s = settings or get_settings()
    return LLMClient(
        build_provider_chain(s),
        max_retries=s.llm_max_retries,
        timeout_s=s.llm_timeout_s,
    )
