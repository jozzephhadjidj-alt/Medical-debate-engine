"""Offline unit tests for the fixed async CRIT scoring engine."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Sequence
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from mdt_engine.crit import (
    COUNTERARGUMENT_VALIDATION_SYSTEM_PROMPT,
    COUNTERARGUMENTS_SYSTEM_PROMPT,
    MAX_DOCUMENT_CHARS,
    SUPPORTING_VALIDATION_SYSTEM_PROMPT,
    CritEngine,
    _ExtractedClaim,
    _ReasonList,
    _ValidationScore,
    compute_crit_scores,
)
from mdt_engine.llm_client import StructuredResponse, TokenUsage
from mdt_engine.schemas import ArgumentValidation, CritBreakdown

T = TypeVar("T", bound=BaseModel)


class _StubLLMClient:
    """Offline async stub recording calls and returning deterministic structured responses."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[list[dict[str, Any]], type[BaseModel]]] = []

    async def generate_structured(
        self,
        messages: Sequence[dict[str, Any]],
        response_model: type[T],
        *,
        temperature: float | None = None,
    ) -> StructuredResponse[T]:
        msg_list = [dict(m) for m in messages]
        self.calls.append((msg_list, response_model))
        parsed = await self._handler(msg_list, response_model)
        return StructuredResponse(
            parsed=parsed,
            usage=TokenUsage(
                prompt_tokens=50,
                completion_tokens=20,
                total_tokens=70,
                latency_ms=5.0,
            ),
            model="gemini-2.5-flash",
            provider="gemini",
        )


def _make_validation(
    *,
    argument_type: str,
    gamma: int,
    theta: int,
    reason: str = "Clinical argument",
) -> ArgumentValidation:
    return ArgumentValidation(
        reason=reason,
        argument_type=argument_type,  # type: ignore[arg-type]
        gamma=gamma,
        theta=theta,
        justification="Clinical justification.",
    )


class TestComputeCritScores:
    def test_weighted_score_math(self) -> None:
        supporting = [
            _make_validation(argument_type="supporting", gamma=9, theta=8, reason="Reason A"),
            _make_validation(argument_type="supporting", gamma=7, theta=4, reason="Reason B"),
        ]
        counters = [
            _make_validation(argument_type="counter", gamma=6, theta=10, reason="Counter A"),
            _make_validation(argument_type="counter", gamma=4, theta=5, reason="Counter B"),
        ]

        supporting_score, counter_penalty, final_score = compute_crit_scores(supporting, counters)

        # supporting: (9*8 + 7*4) / (8 + 4) = 100 / 12 = 8.3333...
        # counter:    (6*10 + 4*5) / (2 * (10 + 5)) = 80 / 30 = 2.6666...
        # final:      8.3333... - 2.6666... = 5.6666... -> 5.67
        assert supporting_score == 8.33
        assert counter_penalty == 2.67
        assert final_score == 5.67

    def test_empty_counterarguments_yields_zero_penalty(self) -> None:
        supporting = [
            _make_validation(argument_type="supporting", gamma=8, theta=9, reason="Strong finding"),
        ]
        supporting_score, counter_penalty, final_score = compute_crit_scores(supporting, [])

        assert supporting_score == 8.0
        assert counter_penalty == 0.0
        assert final_score == 8.0

    def test_clamps_lower_bound_to_zero(self) -> None:
        supporting = [
            _make_validation(argument_type="supporting", gamma=1, theta=5, reason="Weak reason"),
        ]
        counters = [
            _make_validation(argument_type="counter", gamma=10, theta=9, reason="Decisive rebuttal"),
        ]

        supporting_score, counter_penalty, final_score = compute_crit_scores(supporting, counters)

        assert supporting_score == 1.0
        assert counter_penalty == 5.0
        assert final_score == 0.0

    def test_clamps_upper_bound_to_ten(self) -> None:
        supporting = [
            _make_validation(argument_type="supporting", gamma=10, theta=10, reason="Gold standard"),
        ]
        supporting_score, counter_penalty, final_score = compute_crit_scores(supporting, [])

        assert supporting_score == 10.0
        assert counter_penalty == 0.0
        assert final_score == 10.0

    def test_empty_supporting_reasons_yields_zero(self) -> None:
        counters = [
            _make_validation(argument_type="counter", gamma=7, theta=8, reason="Strong counter"),
        ]
        supporting_score, counter_penalty, final_score = compute_crit_scores([], counters)

        assert supporting_score == 0.0
        assert counter_penalty == 3.5
        assert final_score == 0.0


class TestCritEngine:
    async def test_uses_separate_rubric_prompts_for_supporting_and_counterarguments(self) -> None:
        async def handler(messages: list[dict[str, Any]], model: type[BaseModel]) -> BaseModel:
            system_text = messages[0]["content"]
            user_text = messages[1]["content"]
            if model is _ExtractedClaim:
                return _ExtractedClaim(
                    claim="Acute bacterial meningitis is the most likely diagnosis."
                )
            if model is _ReasonList:
                if "Document:" in user_text:
                    return _ReasonList(
                        reasons=[
                            "Positive Kernig sign with fever and nuchal rigidity.",
                            "Acute photophobia and severe generalized headache.",
                            "Third reason beyond max_reasons cap.",
                        ]
                    )
                return _ReasonList(
                    reasons=[
                        "Five-day subacute course without focal neurological deficits.",
                        "Absence of petechial rash lowers meningococcal probability.",
                    ]
                )
            if model is _ValidationScore:
                if system_text == SUPPORTING_VALIDATION_SYSTEM_PROMPT:
                    return _ValidationScore(
                        gamma=9,
                        theta=8,
                        justification="Directly supports acute bacterial meningitis.",
                    )
                if system_text == COUNTERARGUMENT_VALIDATION_SYSTEM_PROMPT:
                    return _ValidationScore(
                        gamma=6,
                        theta=7,
                        justification="Moderately weakens bacterial etiology in favor of viral.",
                    )
                raise AssertionError(f"Unexpected validation system prompt: {system_text}")
            raise AssertionError(f"Unexpected schema: {model}")

        stub = _StubLLMClient(handler)
        engine = CritEngine(stub)  # type: ignore[arg-type]

        breakdown, usage = await engine.evaluate_with_usage(
            "Patient presents with fever, positive Kernig sign, neck stiffness, and photophobia."
        )

        assert isinstance(breakdown, CritBreakdown)
        assert breakdown.claim == "Acute bacterial meningitis is the most likely diagnosis."
        assert len(breakdown.supporting_validations) == 2
        assert len(breakdown.counter_validations) == 2
        assert all(v.argument_type == "supporting" for v in breakdown.supporting_validations)
        assert all(v.argument_type == "counter" for v in breakdown.counter_validations)
        assert breakdown.supporting_score == 9.0
        assert breakdown.counter_penalty == 3.0
        assert breakdown.final_score == 6.0

        # 1 claim + 2 discovery + 4 validations = 7 calls * 70 tokens
        assert usage.total_tokens == 490
        assert usage.latency_ms >= 0.0

        validation_calls = [
            msgs for msgs, schema in stub.calls if schema is _ValidationScore
        ]
        assert len(validation_calls) == 4
        supporting_prompts = [
            msgs[0]["content"]
            for msgs in validation_calls
            if "Supporting Reason:" in msgs[1]["content"]
        ]
        counter_prompts = [
            msgs[0]["content"]
            for msgs in validation_calls
            if "Counterargument:" in msgs[1]["content"]
        ]
        assert len(supporting_prompts) == 2
        assert len(counter_prompts) == 2
        assert all(p == SUPPORTING_VALIDATION_SYSTEM_PROMPT for p in supporting_prompts)
        assert all(p == COUNTERARGUMENT_VALIDATION_SYSTEM_PROMPT for p in counter_prompts)
        assert SUPPORTING_VALIDATION_SYSTEM_PROMPT != COUNTERARGUMENT_VALIDATION_SYSTEM_PROMPT
        assert "refutes" in COUNTERARGUMENT_VALIDATION_SYSTEM_PROMPT.lower()
        assert "weakens" in COUNTERARGUMENT_VALIDATION_SYSTEM_PROMPT.lower()

    async def test_validations_execute_concurrently_via_asyncio_gather(self) -> None:
        active_validations = 0
        max_concurrent_validations = 0
        all_four_started = asyncio.Event()

        async def handler(messages: list[dict[str, Any]], model: type[BaseModel]) -> BaseModel:
            nonlocal active_validations, max_concurrent_validations
            user_text = messages[1]["content"]
            if model is _ExtractedClaim:
                return _ExtractedClaim(claim="Pulmonary embolism is the primary cause.")
            if model is _ReasonList:
                if "Document:" in user_text:
                    return _ReasonList(reasons=["Tachycardia and hypoxemia.", "Recent surgery."])
                return _ReasonList(reasons=["Normal D-dimer.", "Alternative pneumonia infiltrate."])
            if model is _ValidationScore:
                active_validations += 1
                max_concurrent_validations = max(max_concurrent_validations, active_validations)
                if active_validations == 4:
                    all_four_started.set()
                await asyncio.wait_for(all_four_started.wait(), timeout=2.0)
                active_validations -= 1
                return _ValidationScore(gamma=8, theta=8, justification="Concurrent check.")
            raise AssertionError(f"Unexpected schema: {model}")

        stub = _StubLLMClient(handler)
        engine = CritEngine(stub)  # type: ignore[arg-type]

        breakdown = await engine.evaluate("Post-op patient with sudden dyspnea and hypoxemia.")

        assert isinstance(breakdown, CritBreakdown)
        assert max_concurrent_validations == 4

    async def test_evaluate_handles_empty_counterarguments(self) -> None:
        async def handler(messages: list[dict[str, Any]], model: type[BaseModel]) -> BaseModel:
            user_text = messages[1]["content"]
            if model is _ExtractedClaim:
                return _ExtractedClaim(claim="Confirmed STEMI requires emergent PCI.")
            if model is _ReasonList:
                if "Document:" in user_text:
                    return _ReasonList(reasons=["ST elevation in leads V1-V4 with troponin rise."])
                return _ReasonList(reasons=[])
            if model is _ValidationScore:
                return _ValidationScore(gamma=10, theta=9, justification="Diagnostic ECG criteria.")
            raise AssertionError(f"Unexpected schema: {model}")

        stub = _StubLLMClient(handler)
        engine = CritEngine(stub)  # type: ignore[arg-type]

        breakdown = await engine.evaluate("ECG shows anterior ST elevations with elevated troponin.")

        assert breakdown.counter_validations == []
        assert breakdown.supporting_score == 10.0
        assert breakdown.counter_penalty == 0.0
        assert breakdown.final_score == 10.0

    async def test_rejects_empty_document_and_has_no_legacy_recursion_state(self) -> None:
        async def handler(messages: list[dict[str, Any]], model: type[BaseModel]) -> BaseModel:
            raise AssertionError("LLM should not be invoked for empty documents.")

        stub = _StubLLMClient(handler)
        engine = CritEngine(stub)  # type: ignore[arg-type]

        assert not hasattr(engine, "visited_claims")
        sig = inspect.signature(engine.evaluate)
        assert set(sig.parameters) == {"document", "case_context"}
        assert sig.parameters["case_context"].default == ""

        with pytest.raises(ValueError, match="empty"):
            await engine.evaluate("   \n\t  ")

    async def test_case_context_forwarded_to_counterargument_and_validation_prompts(self) -> None:
        assert MAX_DOCUMENT_CHARS == 8000
        assert "confirmed" in COUNTERARGUMENTS_SYSTEM_PROMPT.lower()
        assert "confirmed" in SUPPORTING_VALIDATION_SYSTEM_PROMPT.lower()
        assert "confirmed" in COUNTERARGUMENT_VALIDATION_SYSTEM_PROMPT.lower()

        async def handler(messages: list[dict[str, Any]], model: type[BaseModel]) -> BaseModel:
            user_text = messages[1]["content"]
            if model is _ExtractedClaim:
                return _ExtractedClaim(claim="Chronic mesenteric ischemia explains postprandial pain.")
            if model is _ReasonList:
                if "Document:" in user_text:
                    return _ReasonList(reasons=["Postprandial abdominal discomfort after meals."])
                return _ReasonList(reasons=["Patient is 26 years old with normal CBC and CRP."])
            if model is _ValidationScore:
                return _ValidationScore(
                    gamma=7,
                    theta=8,
                    justification="Evaluated directly against confirmed patient chart.",
                )
            raise AssertionError(f"Unexpected schema: {model}")

        stub = _StubLLMClient(handler)
        engine = CritEngine(stub)  # type: ignore[arg-type]
        case_context = (
            "Patient Symptoms:\nPostprandial bloating and sulfur flatus\n\n"
            "Confirmed Attending Chart Data:\n- Age 26, normal CBC, normal CRP, no weight loss"
        )

        breakdown = await engine.evaluate(
            "Patient Symptoms:\nPostprandial bloating\n\nDr. Alternative's Summary:\nConsider CMI.",
            case_context=case_context,
        )

        assert isinstance(breakdown, CritBreakdown)
        counter_gen_calls = [
            msgs
            for msgs, schema in stub.calls
            if schema is _ReasonList and "Document:" not in msgs[1]["content"]
        ]
        validation_calls = [
            msgs for msgs, schema in stub.calls if schema is _ValidationScore
        ]
        assert len(counter_gen_calls) == 1
        assert len(validation_calls) == 2

        for msgs in [*counter_gen_calls, *validation_calls]:
            user_prompt = msgs[1]["content"]
            assert "Patient Case Context:" in user_prompt
            assert "Age 26, normal CBC, normal CRP, no weight loss" in user_prompt
            assert "Postprandial bloating and sulfur flatus" in user_prompt
