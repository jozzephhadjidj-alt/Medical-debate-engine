"""Offline unit tests for the async resilient LLMClient."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import openai
import pytest
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from mdt_engine.config import Settings
from mdt_engine.llm_client import LLMClient, LLMResponseError, TokenUsage


class _SampleOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diagnosis: str = Field(..., min_length=1)
    confidence: int = Field(..., ge=1, le=10)


def _make_completion(
    *,
    parsed: object | None = None,
    content: str | None = None,
    refusal: str | None = None,
    prompt_tokens: int = 120,
    completion_tokens: int = 45,
    total_tokens: int | None = 165,
) -> SimpleNamespace:
    message = SimpleNamespace(parsed=parsed, content=content, refusal=refusal)
    choice = SimpleNamespace(message=message)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
    return SimpleNamespace(choices=[choice], usage=usage)


def _make_mock_openai_client(side_effect: object) -> tuple[SimpleNamespace, AsyncMock]:
    parse_mock = AsyncMock(side_effect=side_effect)
    completions = SimpleNamespace(parse=parse_mock)
    chat = SimpleNamespace(completions=completions)
    client = SimpleNamespace(chat=chat, close=AsyncMock())
    return client, parse_mock


def _make_http_response(status_code: int) -> httpx.Response:
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=request)


class TestLLMClientConfiguration:
    def test_gemini_provider_requires_api_key(self) -> None:
        settings = Settings(
            _env_file=None,
            llm_provider="gemini",
            gemini_api_key=SecretStr(""),
        )
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            LLMClient(settings=settings)

    async def test_gemini_provider_initializes_with_single_key(self) -> None:
        settings = Settings(
            _env_file=None,
            llm_provider="gemini",
            gemini_api_key=SecretStr("test-gemini-key"),
            gemini_model="gemini-2.5-flash",
        )
        async with LLMClient(settings=settings) as llm:
            assert llm.provider == "gemini"
            assert llm.model == "gemini-2.5-flash"
            assert llm.base_url == settings.gemini_base_url

    async def test_ollama_provider_initializes_without_gemini_key(self) -> None:
        settings = Settings(
            _env_file=None,
            llm_provider="ollama",
            gemini_api_key=SecretStr(""),
            ollama_model="llama3.1:8b",
            ollama_base_url="http://localhost:11434/v1",
        )
        async with LLMClient(settings=settings) as llm:
            assert llm.provider == "ollama"
            assert llm.model == "llama3.1:8b"
            assert llm.base_url == "http://localhost:11434/v1"

    def test_inherits_retry_and_concurrency_defaults_from_settings(self) -> None:
        settings = Settings(_env_file=None, llm_provider="ollama")
        assert settings.max_concurrent_llm_calls == 3
        assert settings.llm_max_attempts == 8
        assert settings.llm_retry_initial_seconds == 1.5
        assert settings.llm_retry_max_seconds == 30.0

        llm = LLMClient(settings=settings)
        assert llm._max_attempts == 8
        assert llm._retry_initial_seconds == 1.5
        assert llm._retry_max_seconds == 30.0
        assert llm._max_concurrent_calls == 3

        with pytest.raises(ValueError, match="max_concurrent_calls"):
            LLMClient(settings=settings, max_concurrent_calls=0)


class TestGenerateStructured:
    async def test_returns_validated_model_and_token_usage(self) -> None:
        expected = _SampleOutput(diagnosis="Acute Bacterial Meningitis", confidence=9)
        completion = _make_completion(
            parsed=expected,
            prompt_tokens=210,
            completion_tokens=64,
            total_tokens=274,
        )
        mock_client, parse_mock = _make_mock_openai_client([completion])
        settings = Settings(
            _env_file=None,
            llm_provider="gemini",
            gemini_api_key=SecretStr("test-key"),
            gemini_model="gemini-2.5-flash",
        )
        llm = LLMClient(settings=settings, client=mock_client)  # type: ignore[arg-type]

        messages = [{"role": "user", "content": "Evaluate this case."}]
        result = await llm.generate_structured(messages, _SampleOutput, temperature=0.2)

        assert result.parsed == expected
        assert result.provider == "gemini"
        assert result.model == "gemini-2.5-flash"
        assert result.usage.prompt_tokens == 210
        assert result.usage.completion_tokens == 64
        assert result.usage.total_tokens == 274
        assert result.usage.latency_ms >= 0.0

        parse_mock.assert_awaited_once_with(
            model="gemini-2.5-flash",
            messages=messages,
            response_format=_SampleOutput,
            temperature=0.2,
        )

    async def test_validates_json_content_when_parsed_is_none(self) -> None:
        completion = _make_completion(
            parsed=None,
            content='{"diagnosis": "Viral Meningitis", "confidence": 7}',
            prompt_tokens=100,
            completion_tokens=30,
            total_tokens=None,
        )
        mock_client, _ = _make_mock_openai_client([completion])
        settings = Settings(_env_file=None, llm_provider="ollama")
        llm = LLMClient(settings=settings, client=mock_client)  # type: ignore[arg-type]

        result = await llm.generate_structured(
            [{"role": "user", "content": "Test"}], _SampleOutput
        )

        assert result.parsed == _SampleOutput(diagnosis="Viral Meningitis", confidence=7)
        assert result.usage.total_tokens == 130

    async def test_raises_on_refusal_or_invalid_payload(self) -> None:
        refusal_completion = _make_completion(refusal="Cannot comply.")
        mock_client, _ = _make_mock_openai_client([refusal_completion])
        settings = Settings(_env_file=None, llm_provider="ollama")
        llm = LLMClient(settings=settings, client=mock_client)  # type: ignore[arg-type]

        with pytest.raises(LLMResponseError, match="refused"):
            await llm.generate_structured([{"role": "user", "content": "Test"}], _SampleOutput)

        invalid_completion = _make_completion(parsed=None, content='{"diagnosis": "", "confidence": 99}')
        mock_client_bad, _ = _make_mock_openai_client([invalid_completion])
        llm_bad = LLMClient(settings=settings, client=mock_client_bad)  # type: ignore[arg-type]

        with pytest.raises(LLMResponseError, match="_SampleOutput"):
            await llm_bad.generate_structured([{"role": "user", "content": "Test"}], _SampleOutput)


class TestRetryBehavior:
    async def test_retries_on_rate_limit_and_transient_errors_until_success(self) -> None:
        expected = _SampleOutput(diagnosis="CVST", confidence=8)
        rate_limit_err = openai.RateLimitError(
            "429 Too Many Requests",
            response=_make_http_response(429),
            body=None,
        )
        server_err = openai.InternalServerError(
            "503 Service Unavailable",
            response=_make_http_response(503),
            body=None,
        )
        conn_err = openai.APIConnectionError(
            request=httpx.Request("POST", "https://example.invalid/v1/chat/completions")
        )
        success = _make_completion(parsed=expected)

        mock_client, parse_mock = _make_mock_openai_client(
            [rate_limit_err, server_err, conn_err, success]
        )
        settings = Settings(_env_file=None, llm_provider="gemini", gemini_api_key=SecretStr("k"))
        llm = LLMClient(
            settings=settings,
            client=mock_client,  # type: ignore[arg-type]
            max_attempts=5,
            retry_initial_seconds=0.0,
            retry_max_seconds=0.0,
            retry_jitter_seconds=0.0,
        )

        result = await llm.generate_structured(
            [{"role": "user", "content": "Retry test"}], _SampleOutput
        )

        assert result.parsed == expected
        assert parse_mock.await_count == 4

    async def test_raises_after_exhausting_retry_attempts(self) -> None:
        rate_limit_err = openai.RateLimitError(
            "429 Too Many Requests",
            response=_make_http_response(429),
            body=None,
        )
        mock_client, parse_mock = _make_mock_openai_client(
            [rate_limit_err, rate_limit_err, rate_limit_err]
        )
        settings = Settings(_env_file=None, llm_provider="gemini", gemini_api_key=SecretStr("k"))
        llm = LLMClient(
            settings=settings,
            client=mock_client,  # type: ignore[arg-type]
            max_attempts=3,
            retry_initial_seconds=0.0,
            retry_max_seconds=0.0,
            retry_jitter_seconds=0.0,
        )

        with pytest.raises(openai.RateLimitError):
            await llm.generate_structured(
                [{"role": "user", "content": "Exhaust retries"}], _SampleOutput
            )

        assert parse_mock.await_count == 3

    async def test_does_not_retry_non_transient_client_errors(self) -> None:
        bad_request = openai.BadRequestError(
            "400 Bad Request",
            response=_make_http_response(400),
            body=None,
        )
        mock_client, parse_mock = _make_mock_openai_client([bad_request])
        settings = Settings(_env_file=None, llm_provider="gemini", gemini_api_key=SecretStr("k"))
        llm = LLMClient(
            settings=settings,
            client=mock_client,  # type: ignore[arg-type]
            max_attempts=4,
            retry_initial_seconds=0.0,
            retry_max_seconds=0.0,
            retry_jitter_seconds=0.0,
        )

        with pytest.raises(openai.BadRequestError):
            await llm.generate_structured(
                [{"role": "user", "content": "Invalid request"}], _SampleOutput
            )

        assert parse_mock.await_count == 1


class TestConcurrencySemaphore:
    async def test_caps_concurrent_llm_calls_using_settings_semaphore(self) -> None:
        in_flight = 0
        max_in_flight = 0
        expected = _SampleOutput(diagnosis="SIBO", confidence=8)

        async def delayed_parse(**_: object) -> SimpleNamespace:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                await asyncio.sleep(0.03)
                return _make_completion(parsed=expected)
            finally:
                in_flight -= 1

        mock_client, parse_mock = _make_mock_openai_client(delayed_parse)
        settings = Settings(
            _env_file=None,
            llm_provider="ollama",
            max_concurrent_llm_calls=2,
        )
        llm = LLMClient(settings=settings, client=mock_client)  # type: ignore[arg-type]

        results = await asyncio.gather(
            *(
                llm.generate_structured(
                    [{"role": "user", "content": f"Request {idx}"}],
                    _SampleOutput,
                )
                for idx in range(6)
            )
        )

        assert len(results) == 6
        assert all(item.parsed == expected for item in results)
        assert parse_mock.await_count == 6
        assert max_in_flight == 2


def test_token_usage_addition() -> None:
    first = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15, latency_ms=12.34)
    second = TokenUsage(prompt_tokens=20, completion_tokens=8, total_tokens=28, latency_ms=7.66)
    combined = first + second
    assert combined == TokenUsage(
        prompt_tokens=30,
        completion_tokens=13,
        total_tokens=43,
        latency_ms=20.0,
    )
