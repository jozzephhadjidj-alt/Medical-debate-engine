"""Async LLM client with Pydantic v2 structured outputs and tenacity retry handling."""

from __future__ import annotations

import asyncio
import logging
import time
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Generic, Literal, Self, TypeVar

import openai
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from tenacity import (
    AsyncRetrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from mdt_engine.config import Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMResponseError(RuntimeError):
    """Raised when an LLM refuses or returns invalid structured output."""


class TokenUsage(BaseModel):
    """Token consumption and wall-clock latency metadata for one or more LLM calls."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)

    def __add__(self, other: TokenUsage) -> TokenUsage:
        if not isinstance(other, TokenUsage):
            return NotImplemented
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            latency_ms=round(self.latency_ms + other.latency_ms, 2),
        )


@dataclass(frozen=True, slots=True)
class StructuredResponse(Generic[T]):
    """Validated Pydantic output paired with token usage and provider metadata."""

    parsed: T
    usage: TokenUsage
    model: str
    provider: Literal["gemini", "ollama"]


def _is_retryable_error(exc: BaseException) -> bool:
    """Return True for HTTP 429, 5xx, timeout, and transient connection errors."""
    if isinstance(
        exc,
        (
            openai.RateLimitError,
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.InternalServerError,
        ),
    ):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


class LLMClient:
    """Async structured-output client supporting Gemini and Ollama via OpenAI SDK."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: AsyncOpenAI | None = None,
        max_attempts: int | None = None,
        retry_initial_seconds: float | None = None,
        retry_max_seconds: float | None = None,
        retry_jitter_seconds: float = 1.0,
        max_concurrent_calls: int | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        resolved_max_attempts = (
            self.settings.llm_max_attempts if max_attempts is None else max_attempts
        )
        resolved_retry_initial = (
            self.settings.llm_retry_initial_seconds
            if retry_initial_seconds is None
            else retry_initial_seconds
        )
        resolved_retry_max = (
            self.settings.llm_retry_max_seconds if retry_max_seconds is None else retry_max_seconds
        )
        resolved_max_concurrent = (
            self.settings.max_concurrent_llm_calls
            if max_concurrent_calls is None
            else max_concurrent_calls
        )

        if resolved_max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        if resolved_max_concurrent < 1:
            raise ValueError("max_concurrent_calls must be at least 1.")

        self.provider: Literal["gemini", "ollama"] = self.settings.llm_provider
        self._max_attempts = resolved_max_attempts
        self._retry_initial_seconds = resolved_retry_initial
        self._retry_max_seconds = resolved_retry_max
        self._retry_jitter_seconds = retry_jitter_seconds
        self._max_concurrent_calls = resolved_max_concurrent
        self._loop_semaphores: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Semaphore
        ] = weakref.WeakKeyDictionary()

        if self.provider == "gemini":
            self.base_url = self.settings.gemini_base_url
            self.model = self.settings.gemini_model
            api_key = self.settings.gemini_api_key.get_secret_value().strip()
            if client is None and not api_key:
                raise ValueError("GEMINI_API_KEY must be set when llm_provider='gemini'.")
        else:
            self.base_url = self.settings.ollama_base_url
            self.model = self.settings.ollama_model
            api_key = "ollama"

        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else AsyncOpenAI(
                api_key=api_key,
                base_url=self.base_url,
                max_retries=0,
            )
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying AsyncOpenAI transport if owned by this client."""
        if self._owns_client:
            await self._client.close()

    def _get_semaphore(self) -> asyncio.Semaphore:
        """Return a lazily initialized concurrency semaphore bound to the running event loop."""
        loop = asyncio.get_running_loop()
        semaphore = self._loop_semaphores.get(loop)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self._max_concurrent_calls)
            self._loop_semaphores[loop] = semaphore
        return semaphore

    async def _call_parse(self, request_kwargs: dict[str, Any]) -> Any:
        parse_fn = getattr(self._client.chat.completions, "parse", None)
        if parse_fn is None:
            parse_fn = self._client.beta.chat.completions.parse
        return await parse_fn(**request_kwargs)

    @staticmethod
    def _extract_parsed(completion: Any, response_model: type[T]) -> T:
        choices = getattr(completion, "choices", None)
        if not choices:
            raise LLMResponseError("LLM returned no completion choices.")

        message = choices[0].message
        refusal = getattr(message, "refusal", None)
        if refusal:
            raise LLMResponseError(f"LLM refused structured output request: {refusal}")

        parsed_obj = getattr(message, "parsed", None)
        if parsed_obj is not None:
            if isinstance(parsed_obj, response_model):
                return parsed_obj
            try:
                return response_model.model_validate(parsed_obj)
            except ValidationError as exc:
                raise LLMResponseError(
                    f"LLM returned parsed payload failing {response_model.__name__} validation."
                ) from exc

        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            try:
                return response_model.model_validate_json(content)
            except ValidationError as exc:
                raise LLMResponseError(
                    f"LLM returned JSON content failing {response_model.__name__} validation."
                ) from exc

        raise LLMResponseError(
            f"LLM response contained neither parsed output nor JSON content for {response_model.__name__}."
        )

    @staticmethod
    def _extract_usage(completion: Any, latency_ms: float) -> TokenUsage:
        raw_usage = getattr(completion, "usage", None)
        prompt_tokens = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(raw_usage, "completion_tokens", 0) or 0)
        raw_total = getattr(raw_usage, "total_tokens", None)
        total_tokens = (
            int(raw_total) if raw_total is not None else prompt_tokens + completion_tokens
        )
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 2),
        )

    async def generate_structured(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        response_model: type[T],
        *,
        temperature: float | None = None,
    ) -> StructuredResponse[T]:
        """Generate a Pydantic-validated response with retry backoff and usage telemetry."""
        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "response_format": response_model,
        }
        if temperature is not None:
            request_kwargs["temperature"] = temperature

        retrying = AsyncRetrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=wait_exponential_jitter(
                multiplier=self._retry_initial_seconds,
                max=self._retry_max_seconds,
                jitter=self._retry_jitter_seconds,
            ),
            retry=retry_if_exception(_is_retryable_error),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        )

        semaphore = self._get_semaphore()
        started_at = time.perf_counter()
        completion: Any = None
        async for attempt in retrying:
            with attempt:
                async with semaphore:
                    completion = await self._call_parse(request_kwargs)

        latency_ms = (time.perf_counter() - started_at) * 1000.0
        parsed = self._extract_parsed(completion, response_model)
        usage = self._extract_usage(completion, latency_ms)

        logger.debug(
            "Structured LLM call succeeded provider=%s model=%s schema=%s total_tokens=%d latency_ms=%.2f",
            self.provider,
            self.model,
            response_model.__name__,
            usage.total_tokens,
            usage.latency_ms,
        )

        return StructuredResponse(
            parsed=parsed,
            usage=usage,
            model=self.model,
            provider=self.provider,
        )
