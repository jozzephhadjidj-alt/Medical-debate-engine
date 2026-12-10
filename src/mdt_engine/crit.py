"""Async Critical Reading Inquisitive Template (CRIT) scoring engine."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, Field

from mdt_engine.llm_client import LLMClient, TokenUsage
from mdt_engine.schemas import ArgumentValidation, CritBreakdown

logger = logging.getLogger(__name__)

MAX_DOCUMENT_CHARS = 8000

CLAIM_EXTRACTION_SYSTEM_PROMPT = (
    "You are a clinical reasoning analyst. Extract the single primary clinical claim "
    "from the provided document. Keep the claim concise (under 50 words) and faithful "
    "to the document."
)

SUPPORTING_REASONS_SYSTEM_PROMPT = (
    "You are a clinical reasoning analyst. Identify 2 to 3 distinct supporting reasons "
    "from the provided document that directly back up the stated clinical claim."
)

COUNTERARGUMENTS_SYSTEM_PROMPT = (
    "You are a clinical reasoning analyst. Generate 2 to 3 distinct, clinically plausible "
    "counterarguments or rival diagnostic challenges that could weaken or refute the "
    "stated clinical claim. When Patient Case Context is provided, ground your challenges "
    "in the patient's symptoms, demographics, and confirmed Attending Chart or lab findings, "
    "explicitly flagging any contradiction between the claim and confirmed patient data."
)

SUPPORTING_VALIDATION_SYSTEM_PROMPT = (
    "You are an impartial medical CRIT evaluator assessing a SUPPORTING REASON.\n"
    "Rate how strongly the given reason SUPPORTS the main clinical claim on two 1-10 scales:\n"
    "1. gamma (1-10): Logical validity and strength of support for the claim "
    "(10 = decisive direct support, 1 = weak or irrelevant support).\n"
    "2. theta (1-10): Clinical and evidentiary credibility of the reason and its basis "
    "(10 = well-established clinical evidence, 1 = speculative or unsupported).\n"
    "When Patient Case Context is provided, explicitly check whether the reason aligns with "
    "or contradicts confirmed patient labs, Attending Chart findings, or demographics; "
    "penalize gamma and theta if the argument contradicts confirmed patient data.\n"
    "Provide a concise clinical justification for both scores."
)

COUNTERARGUMENT_VALIDATION_SYSTEM_PROMPT = (
    "You are an impartial medical CRIT evaluator assessing a COUNTERARGUMENT.\n"
    "Rate how strongly the given rival point REFUTES, CHALLENGES, or WEAKENS the main "
    "clinical claim on two 1-10 scales:\n"
    "1. gamma (1-10): Refutation strength — how powerfully this counterargument undermines "
    "or weakens the claim (10 = decisive refutation of the claim, 1 = negligible challenge).\n"
    "2. theta (1-10): Clinical and evidentiary credibility of the counterargument and its basis "
    "(10 = well-established clinical evidence, 1 = speculative or unsupported).\n"
    "When Patient Case Context is provided, explicitly check whether the counterargument "
    "is corroborated by or contradicts confirmed patient labs, Attending Chart findings, "
    "or demographics.\n"
    "Do NOT score how well it supports the claim; score how strongly it refutes or weakens it. "
    "Provide a concise clinical justification for both scores."
)


class _CritModel(BaseModel):
    """Internal base model for structured CRIT intermediate outputs."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _ExtractedClaim(_CritModel):
    claim: str = Field(
        ...,
        min_length=1,
        description="Concise primary clinical claim extracted from the document.",
    )


class _ReasonList(_CritModel):
    reasons: list[str] = Field(
        default_factory=list,
        description="List of concise supporting reasons or counterarguments.",
    )


class _ValidationScore(_CritModel):
    gamma: int = Field(
        ...,
        ge=1,
        le=10,
        description="Argument validity or refutation strength on a 1-10 scale.",
    )
    theta: int = Field(
        ...,
        ge=1,
        le=10,
        description="Clinical and source credibility score on a 1-10 scale.",
    )
    justification: str = Field(
        ...,
        min_length=1,
        description="Brief clinical rationale justifying gamma and theta.",
    )


def _clamp_score(value: float) -> float:
    return max(0.0, min(10.0, value))


def compute_crit_scores(
    supporting_validations: Sequence[ArgumentValidation],
    counter_validations: Sequence[ArgumentValidation],
) -> tuple[float, float, float]:
    """Compute weighted supporting score, counter penalty, and clamped 0-10 final CRIT score."""
    supporting_raw = 0.0
    if supporting_validations:
        support_weight = sum(item.theta for item in supporting_validations)
        if support_weight > 0:
            supporting_raw = (
                sum(item.gamma * item.theta for item in supporting_validations) / support_weight
            )

    counter_raw = 0.0
    if counter_validations:
        counter_weight = sum(item.theta for item in counter_validations)
        if counter_weight > 0:
            counter_raw = sum(item.gamma * item.theta for item in counter_validations) / (
                2 * counter_weight
            )

    supporting_score = round(_clamp_score(supporting_raw), 2)
    counter_penalty = round(_clamp_score(counter_raw), 2)
    final_score = round(_clamp_score(supporting_raw - counter_raw), 2)
    return supporting_score, counter_penalty, final_score


class CritEngine:
    """Async structured CRIT evaluator for clinical debate arguments."""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        max_reasons: int = 2,
        max_document_chars: int = MAX_DOCUMENT_CHARS,
    ) -> None:
        if max_reasons < 1:
            raise ValueError("max_reasons must be at least 1.")
        if max_document_chars < 1:
            raise ValueError("max_document_chars must be at least 1.")

        self._llm = llm_client
        self._max_reasons = max_reasons
        self._max_document_chars = max_document_chars

    def _prepare_document(self, document: str) -> str:
        cleaned = document.strip()
        if not cleaned:
            raise ValueError("Document must not be empty.")
        if len(cleaned) > self._max_document_chars:
            return cleaned[: self._max_document_chars] + "..."
        return cleaned

    def _prepare_case_context(self, case_context: str) -> str:
        cleaned = case_context.strip()
        if len(cleaned) > self._max_document_chars:
            return cleaned[: self._max_document_chars] + "..."
        return cleaned

    async def extract_claim(self, document: str) -> tuple[str, TokenUsage]:
        """Extract the main clinical claim from a document."""
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": CLAIM_EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": document},
        ]
        response = await self._llm.generate_structured(messages, _ExtractedClaim)
        return response.parsed.claim, response.usage

    async def find_supporting_reasons(
        self, claim: str, document: str
    ) -> tuple[list[str], TokenUsage]:
        """Identify supporting reasons from the document that back up the claim."""
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": SUPPORTING_REASONS_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Claim:\n{claim}\n\nDocument:\n{document}",
            },
        ]
        response = await self._llm.generate_structured(messages, _ReasonList)
        reasons = [item.strip() for item in response.parsed.reasons if item.strip()]
        return reasons[: self._max_reasons], response.usage

    async def find_counterarguments(
        self,
        claim: str,
        case_context: str = "",
    ) -> tuple[list[str], TokenUsage]:
        """Generate rival counterarguments that challenge the claim."""
        cleaned_context = self._prepare_case_context(case_context)
        user_content = (
            f"Patient Case Context:\n{cleaned_context}\n\nClaim:\n{claim}"
            if cleaned_context
            else f"Claim:\n{claim}"
        )
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": COUNTERARGUMENTS_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        response = await self._llm.generate_structured(messages, _ReasonList)
        counters = [item.strip() for item in response.parsed.reasons if item.strip()]
        return counters[: self._max_reasons], response.usage

    async def validate_supporting_reason(
        self,
        reason: str,
        claim: str,
        case_context: str = "",
    ) -> tuple[ArgumentValidation, TokenUsage]:
        """Score how strongly a supporting reason backs up the claim."""
        cleaned_context = self._prepare_case_context(case_context)
        user_content = (
            f"Patient Case Context:\n{cleaned_context}\n\nClaim: {claim}\nSupporting Reason: {reason}"
            if cleaned_context
            else f"Claim: {claim}\nSupporting Reason: {reason}"
        )
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": SUPPORTING_VALIDATION_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        response = await self._llm.generate_structured(messages, _ValidationScore)
        validation = ArgumentValidation(
            reason=reason,
            argument_type="supporting",
            gamma=response.parsed.gamma,
            theta=response.parsed.theta,
            justification=response.parsed.justification,
        )
        return validation, response.usage

    async def validate_counterargument(
        self,
        counterargument: str,
        claim: str,
        case_context: str = "",
    ) -> tuple[ArgumentValidation, TokenUsage]:
        """Score how strongly a counterargument refutes or weakens the claim."""
        cleaned_context = self._prepare_case_context(case_context)
        user_content = (
            f"Patient Case Context:\n{cleaned_context}\n\n"
            f"Claim: {claim}\nCounterargument: {counterargument}"
            if cleaned_context
            else f"Claim: {claim}\nCounterargument: {counterargument}"
        )
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": COUNTERARGUMENT_VALIDATION_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        response = await self._llm.generate_structured(messages, _ValidationScore)
        validation = ArgumentValidation(
            reason=counterargument,
            argument_type="counter",
            gamma=response.parsed.gamma,
            theta=response.parsed.theta,
            justification=response.parsed.justification,
        )
        return validation, response.usage

    async def evaluate_with_usage(
        self,
        document: str,
        case_context: str = "",
    ) -> tuple[CritBreakdown, TokenUsage]:
        """Run the full async CRIT pipeline and return both breakdown and aggregated usage."""
        started_at = time.perf_counter()
        prepared_doc = self._prepare_document(document)
        prepared_context = self._prepare_case_context(case_context)

        claim, claim_usage = await self.extract_claim(prepared_doc)
        logger.debug("CRIT extracted claim: %s", claim)

        (supporting_reasons, sup_find_usage), (counterarguments, ctr_find_usage) = (
            await asyncio.gather(
                self.find_supporting_reasons(claim, prepared_doc),
                self.find_counterarguments(claim, case_context=prepared_context),
            )
        )

        validation_results = await asyncio.gather(
            *(
                self.validate_supporting_reason(reason, claim, case_context=prepared_context)
                for reason in supporting_reasons
            ),
            *(
                self.validate_counterargument(counter, claim, case_context=prepared_context)
                for counter in counterarguments
            ),
        )

        num_supporting = len(supporting_reasons)
        supporting_pairs = validation_results[:num_supporting]
        counter_pairs = validation_results[num_supporting:]

        supporting_validations = [pair[0] for pair in supporting_pairs]
        counter_validations = [pair[0] for pair in counter_pairs]

        supporting_score, counter_penalty, final_score = compute_crit_scores(
            supporting_validations, counter_validations
        )

        breakdown = CritBreakdown(
            claim=claim,
            supporting_validations=supporting_validations,
            counter_validations=counter_validations,
            supporting_score=supporting_score,
            counter_penalty=counter_penalty,
            final_score=final_score,
        )

        usages = [claim_usage, sup_find_usage, ctr_find_usage] + [
            pair[1] for pair in validation_results
        ]
        total_usage = TokenUsage(
            prompt_tokens=sum(u.prompt_tokens for u in usages),
            completion_tokens=sum(u.completion_tokens for u in usages),
            total_tokens=sum(u.total_tokens for u in usages),
            latency_ms=round((time.perf_counter() - started_at) * 1000.0, 2),
        )

        logger.info(
            "CRIT evaluation complete final_score=%.2f supporting=%.2f counter_penalty=%.2f "
            "total_tokens=%d latency_ms=%.2f",
            breakdown.final_score,
            breakdown.supporting_score,
            breakdown.counter_penalty,
            total_usage.total_tokens,
            total_usage.latency_ms,
        )
        return breakdown, total_usage

    async def evaluate(self, document: str, case_context: str = "") -> CritBreakdown:
        """Run the full async CRIT pipeline and return a validated CritBreakdown."""
        breakdown, _ = await self.evaluate_with_usage(document, case_context=case_context)
        return breakdown
