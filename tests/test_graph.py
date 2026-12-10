"""Offline unit tests for the async LangGraph MDT debate orchestrator."""

from __future__ import annotations

import ast
import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from mdt_engine import (
    ConsensusReport,
    CritBreakdown,
    DifferentialItem,
    DiscussionEntry,
    DoctorTurn,
    InitialDifferential,
    KnowledgeBaseNotFoundError,
    MDTDebateEngine,
    PrioritizedDiagnosis,
    RetrievedChunk,
    TokenUsage,
    compute_debate_balance_ratio,
)
from mdt_engine.graph import _build_crit_evaluation_document
from mdt_engine.schemas import ArgumentValidation

T = TypeVar("T", bound=BaseModel)


def _make_initial_differential(
    philosophy: str,
    diagnoses: Sequence[tuple[str, str, str]],
) -> InitialDifferential:
    return InitialDifferential(
        philosophy=philosophy,  # type: ignore[arg-type]
        summary=f"Opening {philosophy} clinical stance.",
        diagnoses=[
            DifferentialItem(
                diagnosis=name,
                symptom_fit=fit,
                key_diagnostic_test=test,
            )
            for name, fit, test in diagnoses
        ],
    )


def _make_doctor_turn(
    *,
    summary: str,
    reasoning: str,
    differential: Sequence[str],
    rebuttal: str = "",
    conceded: Sequence[str] = (),
    citations: Sequence[str] = ("[Source 1] Clinical Guideline",),
) -> DoctorTurn:
    return DoctorTurn(
        summary=summary,
        clinical_reasoning=reasoning,
        rebuttal=rebuttal,
        recommended_next_steps=["Focused bedside exam and first-line labs"],
        citations=list(citations),
        current_differential=list(differential),
        conceded_diagnoses=list(conceded),
    )


def _make_crit_breakdown(claim: str, final_score: float) -> CritBreakdown:
    return CritBreakdown(
        claim=claim,
        supporting_validations=[
            ArgumentValidation(
                reason="Supported by patient presentation and guideline [Source 1].",
                argument_type="supporting",
                gamma=8,
                theta=9,
                justification="Strong clinical concordance.",
            )
        ],
        counter_validations=[
            ArgumentValidation(
                reason="Alternative etiology remains possible pending testing.",
                argument_type="counter",
                gamma=4,
                theta=7,
                justification="Reasonable differential challenge.",
            )
        ],
        supporting_score=min(10.0, final_score + 1.0),
        counter_penalty=1.0 if final_score > 0 else 0.0,
        final_score=final_score,
    )


def _make_consensus_report() -> ConsensusReport:
    return ConsensusReport(
        executive_summary=(
            "The MDT prioritizes community-acquired pneumonia as the leading working diagnosis "
            "while maintaining pulmonary embolism as a structured safety-net rule-out."
        ),
        prioritized_differential=[
            PrioritizedDiagnosis(
                diagnosis="Community-Acquired Pneumonia",
                likelihood="High",
                clinical_rationale="Best explains fever, productive cough, and focal crackles [Source 1].",
                recommended_next_step="Chest X-ray, CBC, and basic metabolic panel.",
            ),
            PrioritizedDiagnosis(
                diagnosis="Pulmonary Embolism",
                likelihood="Must-exclude",
                clinical_rationale="Lower base-rate without hemodynamic instability; stratify first.",
                recommended_next_step="Wells score and D-dimer before considering CTA.",
            ),
        ],
        recommended_immediate_action=(
            "Obtain vital signs, pulse oximetry, CBC, CRP, and a standard chest radiograph."
        ),
        unresolved_disagreements=[
            "Threshold for escalating from D-dimer to CT pulmonary angiography."
        ],
    )


class _StubRetriever:
    """Offline retriever recording every query and returning deterministic chunks."""

    def __init__(
        self,
        chunks: Sequence[RetrievedChunk] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.queries: list[tuple[str, int]] = []
        self._error = error
        self._chunks = list(chunks) if chunks is not None else [
            RetrievedChunk(
                source_id="med-001",
                title="Community-Acquired Pneumonia Workup",
                source="Clinical Practice Guidelines",
                content="Obtain chest radiograph and basic labs first in stable patients.",
                score=0.92,
            ),
            RetrievedChunk(
                source_id="med-002",
                title="Pulmonary Embolism Risk Stratification",
                source="Cardiopulmonary Reference",
                content="Apply Wells score and D-dimer before ordering CTA in low-risk patients.",
                score=0.84,
            ),
        ]

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        self.queries.append((query, top_k))
        if self._error is not None:
            raise self._error
        return list(self._chunks[:top_k])


class _StubCritEngine:
    """Offline async CRIT stub tracking call concurrency and deterministic scores."""

    def __init__(
        self,
        *,
        primary_scores: Sequence[float] = (8.0, 8.5, 9.0),
        alternative_scores: Sequence[float] = (6.0, 5.5, 5.0),
        delay_seconds: float = 0.0,
        tokens_per_call: int = 100,
    ) -> None:
        self._primary_scores = list(primary_scores)
        self._alternative_scores = list(alternative_scores)
        self._delay_seconds = delay_seconds
        self._tokens_per_call = tokens_per_call
        self.documents: list[str] = []
        self.case_contexts: list[str] = []
        self._active = 0
        self.max_concurrent = 0
        self._primary_idx = 0
        self._alt_idx = 0

    async def evaluate_with_usage(
        self,
        document: str,
        case_context: str = "",
    ) -> tuple[CritBreakdown, TokenUsage]:
        self._active += 1
        self.max_concurrent = max(self.max_concurrent, self._active)
        self.documents.append(document)
        self.case_contexts.append(case_context)
        try:
            if self._delay_seconds > 0:
                await asyncio.sleep(self._delay_seconds)

            if "Dr. Primary" in document:
                score = self._primary_scores[min(self._primary_idx, len(self._primary_scores) - 1)]
                self._primary_idx += 1
                claim = "Dr. Primary clinical claim"
            else:
                score = self._alternative_scores[
                    min(self._alt_idx, len(self._alternative_scores) - 1)
                ]
                self._alt_idx += 1
                claim = "Dr. Alternative clinical claim"

            usage = TokenUsage(
                prompt_tokens=self._tokens_per_call // 2,
                completion_tokens=self._tokens_per_call // 2,
                total_tokens=self._tokens_per_call,
                latency_ms=4.0,
            )
            return _make_crit_breakdown(claim, score), usage
        finally:
            self._active -= 1


class _EvaluateOnlyCritStub:
    """Stub implementing only `evaluate()` to verify fallback compatibility."""

    async def evaluate(self, document: str) -> CritBreakdown:
        score = 7.5 if "Dr. Primary" in document else 2.5
        return _make_crit_breakdown("Fallback claim", score)


class _StubLLMClient:
    """Offline async LLM stub tracking call order, prompts, and concurrency."""

    def __init__(self, *, doctor_turn_delay: float = 0.0, tokens_per_call: int = 120) -> None:
        self._doctor_turn_delay = doctor_turn_delay
        self._tokens_per_call = tokens_per_call
        self.calls: list[dict[str, Any]] = []
        self._active_doctor_turns = 0
        self.max_concurrent_doctor_turns = 0
        self._primary_turn_count = 0
        self._alt_turn_count = 0

    async def generate_structured(
        self,
        messages: Sequence[dict[str, Any]],
        response_model: type[T],
        *,
        temperature: float | None = None,
    ) -> Any:
        from mdt_engine.llm_client import StructuredResponse

        msg_list = [dict(m) for m in messages]
        system_text = str(msg_list[0]["content"])
        user_text = str(msg_list[-1]["content"])

        self.calls.append(
            {
                "response_model": response_model,
                "system": system_text,
                "user": user_text,
                "temperature": temperature,
            }
        )

        parsed: BaseModel
        if response_model is InitialDifferential:
            if "Occam's Razor" in system_text:
                parsed = _make_initial_differential(
                    "occam",
                    [
                        ("Community-Acquired Pneumonia", "Fever and cough fit CAP.", "Chest X-ray"),
                        ("Acute Bronchitis", "Cough fits bronchitis.", "Clinical evaluation"),
                    ],
                )
            else:
                parsed = _make_initial_differential(
                    "hickam",
                    [
                        ("Pulmonary Embolism", "Dyspnea can signal PE.", "D-dimer / Wells score"),
                        (
                            "Microscopic Polyangiitis",
                            "Rare systemic mimic.",
                            "ANCA serology",
                        ),
                    ],
                )
        elif response_model is DoctorTurn:
            self._active_doctor_turns += 1
            self.max_concurrent_doctor_turns = max(
                self.max_concurrent_doctor_turns, self._active_doctor_turns
            )
            try:
                if self._doctor_turn_delay > 0:
                    await asyncio.sleep(self._doctor_turn_delay)

                if "Dr. Primary" in system_text:
                    self._primary_turn_count += 1
                    parsed = _make_doctor_turn(
                        summary=f"Primary round {self._primary_turn_count}: CAP remains top diagnosis.",
                        reasoning=(
                            "Fever, productive cough, and focal exam align with CAP [Source 1]."
                        ),
                        rebuttal=(
                            "PE has low pre-test probability without red flags [Source 2]."
                            if self._primary_turn_count > 1
                            else ""
                        ),
                        differential=["Community-Acquired Pneumonia"],
                        conceded=["Acute Bronchitis"] if self._primary_turn_count == 1 else [],
                    )
                else:
                    self._alt_turn_count += 1
                    parsed = _make_doctor_turn(
                        summary=(
                            f"Alternative round {self._alt_turn_count}: Must not miss PE."
                        ),
                        reasoning=(
                            "Pleuritic dyspnea warrants risk stratification for PE [Source 2]."
                        ),
                        rebuttal=(
                            "CAP does not exclude concurrent thromboembolism [Source 2]."
                            if self._alt_turn_count > 1
                            else ""
                        ),
                        differential=["Pulmonary Embolism"],
                        conceded=(
                            ["Microscopic Polyangiitis"] if self._alt_turn_count == 1 else []
                        ),
                        citations=["[Source 2] Pulmonary Embolism Risk Stratification"],
                    )
            finally:
                self._active_doctor_turns -= 1
        elif response_model is ConsensusReport:
            parsed = _make_consensus_report()
        else:
            raise AssertionError(f"Unexpected response_model: {response_model}")

        usage = TokenUsage(
            prompt_tokens=self._tokens_per_call - 40,
            completion_tokens=40,
            total_tokens=self._tokens_per_call,
            latency_ms=6.5,
        )
        return StructuredResponse(
            parsed=parsed,  # type: ignore[arg-type]
            usage=usage,
            model="gemini-2.5-flash",
            provider="gemini",
        )


class TestDebateBalanceMath:
    def test_balance_ratio_standard_and_deadlock(self) -> None:
        assert compute_debate_balance_ratio(8.0, 2.0) == 8.0
        assert compute_debate_balance_ratio(6.0, 6.0) == 5.0
        assert compute_debate_balance_ratio(0.0, 0.0) == 5.0


class TestPhaseZeroAndConcurrency:
    async def test_phase_zero_zebra_exclusion_and_rag_grounding(self) -> None:
        llm = _StubLLMClient()
        crit = _StubCritEngine(primary_scores=(8.0,), alternative_scores=(6.0,))
        retriever = _StubRetriever()
        engine = MDTDebateEngine(llm_client=llm, crit_engine=crit, retriever=retriever)

        snapshot = await engine.start_session(
            "45yo with 3 days of fever, productive cough, and mild pleuritic pain",
            thread_id="case-phase0",
        )

        # Paused before human_review after Round 0
        assert snapshot.is_complete is False
        assert snapshot.next_nodes == ("human_review",)
        assert snapshot.current_round == 1
        assert snapshot.consensus_report is None

        # Phase 0: Primary generated strictly BEFORE Alternative, and Primary names excluded
        init_calls = [c for c in llm.calls if c["response_model"] is InitialDifferential]
        assert len(init_calls) == 2
        assert "Occam's Razor" in init_calls[0]["system"]
        assert "Hickam's Dictum" in init_calls[1]["system"]
        assert "ZEBRA HUNTER EXCLUSION CONSTRAINT" in init_calls[1]["user"]
        assert "Community-Acquired Pneumonia" in init_calls[1]["user"]
        assert "Acute Bronchitis" in init_calls[1]["user"]

        # Structured differentials and active lists updated from DoctorTurn.current_differential
        assert snapshot.primary_differential is not None
        assert snapshot.alternative_differential is not None
        assert snapshot.primary_diagnoses == ["Community-Acquired Pneumonia"]
        assert snapshot.alternative_diagnoses == ["Pulmonary Embolism"]

        # RAG chunks stored in state and formatted [Source N] blocks injected into doctor prompts
        assert len(snapshot.retrieved_chunks) == 2
        assert len(retriever.queries) == 1
        turn_calls = [c for c in llm.calls if c["response_model"] is DoctorTurn]
        assert len(turn_calls) == 2
        for call in turn_calls:
            assert "[Source 1] Community-Acquired Pneumonia Workup" in call["user"]
            assert "[Source 2] Pulmonary Embolism Risk Stratification" in call["user"]
            assert "`[Source N]`" in call["user"]

        # Raw CRIT scores, debate balance ratio, and telemetry tracked accurately
        assert snapshot.latest_evaluation is not None
        assert snapshot.latest_evaluation.primary_crit.final_score == 8.0
        assert snapshot.latest_evaluation.alternative_crit.final_score == 6.0
        expected_ratio = round((8.0 / 14.0) * 10.0, 2)
        assert snapshot.latest_evaluation.debate_balance_ratio == expected_ratio
        assert snapshot.crit_score == expected_ratio

        # 4 LLM calls (2 Phase 0 + 2 Round 0) * 120 + 2 CRIT calls * 100 = 680 tokens
        assert snapshot.token_usage.total_tokens == 680
        recorded_nodes = [entry.node for entry in snapshot.node_telemetry]
        assert recorded_nodes == [
            "initialize_diagnoses",
            "retrieve_medical_info",
            "generate_arguments",
        ]
        assert snapshot.total_latency_ms >= 0.0

        # Structured transcript contains typed Pydantic entries (no raw text blobs)
        entry_types = [entry.entry_type for entry in snapshot.discussion]
        assert entry_types == [
            "case_presentation",
            "initial_differential",
            "initial_differential",
            "doctor_turn",
            "doctor_turn",
            "crit_evaluation",
        ]
        assert all(isinstance(entry, DiscussionEntry) for entry in snapshot.discussion)

    async def test_round_zero_turns_and_crit_run_concurrently(self) -> None:
        llm = _StubLLMClient(doctor_turn_delay=0.05)
        crit = _StubCritEngine(delay_seconds=0.05)
        retriever = _StubRetriever()
        engine = MDTDebateEngine(llm_client=llm, crit_engine=crit, retriever=retriever)

        await engine.start_session("Fever and dyspnea", thread_id="case-concurrency")

        assert llm.max_concurrent_doctor_turns == 2
        assert crit.max_concurrent == 2


class TestHitlRoutingAndPersistence:
    async def test_all_four_hitl_actions_and_cumulative_evidence_log(self) -> None:
        llm = _StubLLMClient()
        crit = _StubCritEngine(
            primary_scores=(7.0, 8.0, 8.5, 9.0),
            alternative_scores=(7.0, 6.0, 5.5, 4.5),
        )
        retriever = _StubRetriever()
        engine = MDTDebateEngine(llm_client=llm, crit_engine=crit, retriever=retriever)

        # Start session -> Round 0 complete, paused before human_review
        snap0 = await engine.start_session(
            "62yo with acute cough, fever 38.6C, and mild shortness of breath",
            thread_id="case-hitl",
        )
        assert snap0.current_round == 1
        assert len(retriever.queries) == 1
        assert snap0.clinical_evidence_log == []

        # 1) `continue` -> routes directly to generate_arguments (no RAG re-retrieval)
        snap1 = await engine.resume_session("case-hitl", "continue")
        assert snap1.is_complete is False
        assert snap1.current_round == 2
        assert len(retriever.queries) == 1
        assert snap1.clinical_evidence_log == []
        # Round 1 rebuttal passes opponent context to both doctors
        round1_turns = [c for c in llm.calls if c["response_model"] is DoctorTurn][-2:]
        assert "YOUR OPPONENT'S PREVIOUS POSITION (Dr. Alternative)" in round1_turns[0]["user"]
        assert "YOUR OPPONENT'S PREVIOUS POSITION (Dr. Primary)" in round1_turns[1]["user"]

        # 2) `steer` -> routes to generate_arguments, logs directive without RAG re-retrieval
        steer_msg = "Focus on outpatient vs inpatient triage and avoid unnecessary radiation."
        snap2 = await engine.resume_session("case-hitl", "steer", attending_guidance=steer_msg)
        assert snap2.is_complete is False
        assert snap2.current_round == 3
        assert len(retriever.queries) == 1
        assert snap2.clinical_evidence_log == [steer_msg]
        round2_turns = [c for c in llm.calls if c["response_model"] is DoctorTurn][-2:]
        for call in round2_turns:
            assert steer_msg in call["user"]

        # 3) `inject_evidence` -> routes to retrieve_medical_info THEN generate_arguments
        lab_evidence = "CXR confirms right lower lobe consolidation; D-dimer negative at 180 ng/mL."
        snap3 = await engine.resume_session(
            "case-hitl",
            "inject_evidence",
            attending_guidance=lab_evidence,
        )
        assert snap3.is_complete is False
        assert snap3.current_round == 4
        # Retriever WAS invoked a second time with the new clinical evidence in the query
        assert len(retriever.queries) == 2
        assert lab_evidence in retriever.queries[-1][0]
        # Cumulative evidence log preserved BOTH steer + inject_evidence directives
        assert snap3.clinical_evidence_log == [steer_msg, lab_evidence]
        round3_turns = [c for c in llm.calls if c["response_model"] is DoctorTurn][-2:]
        for call in round3_turns:
            assert steer_msg in call["user"]
            assert lab_evidence in call["user"]

        # CRIT received case_context with symptoms and confirmed Attending Chart data
        for ctx in crit.case_contexts[-2:]:
            assert "62yo with acute cough, fever 38.6C" in ctx
            assert steer_msg in ctx
            assert lab_evidence in ctx

        # Verify directive entries in structured discussion
        directive_entries = [
            entry for entry in snap3.discussion if entry.entry_type == "attending_directive"
        ]
        assert [(d.directive_action, d.message) for d in directive_entries] == [
            ("steer", steer_msg),
            ("inject_evidence", lab_evidence),
        ]

        # 4) `force_consensus` -> routes to generate_consensus -> END
        snap4 = await engine.resume_session("case-hitl", "force_consensus")
        assert snap4.is_complete is True
        assert snap4.next_nodes == ()
        assert snap4.consensus_report is not None
        assert snap4.clinical_evidence_log == [steer_msg, lab_evidence]
        assert len(snap4.evaluations) == 4
        assert snap3.previous_crit_score == snap2.crit_score
        assert snap4.crit_score == snap3.crit_score
        assert snap4.previous_crit_score == snap3.previous_crit_score
        assert snap4.discussion[-1].entry_type == "consensus_report"
        assert snap4.discussion[-1].consensus_report == snap4.consensus_report

        # Verify calibrated consensus prompt rules and chart inclusion
        consensus_calls = [c for c in llm.calls if c["response_model"] is ConsensusReport]
        assert len(consensus_calls) == 1
        assert "base-rate" in consensus_calls[0]["system"].lower()
        assert "CTA" in consensus_calls[0]["system"]
        assert "Must-exclude" in consensus_calls[0]["system"]
        assert steer_msg in consensus_calls[0]["user"]
        assert lab_evidence in consensus_calls[0]["user"]

        # Telemetry recorded every executed node including terminal consensus
        node_names = [t.node for t in snap4.node_telemetry]
        assert node_names.count("retrieve_medical_info") == 2
        assert node_names.count("generate_arguments") == 4
        assert node_names.count("human_review") == 4
        assert node_names.count("generate_consensus") == 1

        # Token usage strictly grew across rounds and includes consensus tokens
        assert snap4.token_usage.total_tokens > snap3.token_usage.total_tokens
        assert snap4.token_usage.total_tokens == (
            # 2 Phase 0 + 8 doctor turns + 1 consensus = 11 LLM calls * 120 = 1320
            # 4 rounds * 2 CRIT calls * 100 = 800
            1320 + 800
        )

        # Snapshot inspection via get_session_state matches final state
        fetched = await engine.get_session_state("case-hitl")
        assert fetched.is_complete is True
        assert fetched.consensus_report == snap4.consensus_report

        # Resuming a completed session fails cleanly
        with pytest.raises(RuntimeError, match="already complete"):
            await engine.resume_session("case-hitl", "continue")


class TestNonInteractiveAndEdgeCases:
    async def test_run_to_consensus_one_and_two_rounds(self) -> None:
        llm = _StubLLMClient()
        crit = _StubCritEngine()
        retriever = _StubRetriever()
        engine = MDTDebateEngine(llm_client=llm, crit_engine=crit, retriever=retriever)

        snap_one = await engine.run_to_consensus("Mild fever and cough", rounds=1)
        assert snap_one.is_complete is True
        assert snap_one.current_round == 1
        assert len(snap_one.evaluations) == 1
        assert snap_one.consensus_report is not None

        snap_two = await engine.run_to_consensus("Mild fever and cough", rounds=2)
        assert snap_two.is_complete is True
        assert snap_two.current_round == 2
        assert len(snap_two.evaluations) == 2
        assert snap_two.consensus_report is not None

    async def test_evaluate_only_crit_stub_and_missing_kb_fallback(self) -> None:
        llm = _StubLLMClient()
        crit = _EvaluateOnlyCritStub()
        retriever = _StubRetriever(error=KnowledgeBaseNotFoundError())
        engine = MDTDebateEngine(
            llm_client=llm,
            crit_engine=crit,  # type: ignore[arg-type]
            retriever=retriever,  # type: ignore[arg-type]
        )

        snap = await engine.run_to_consensus("Headache and photophobia", rounds=1)
        assert snap.is_complete is True
        assert snap.retrieved_chunks == []
        assert snap.latest_evaluation is not None
        assert snap.latest_evaluation.primary_crit.final_score == 7.5
        assert snap.latest_evaluation.alternative_crit.final_score == 2.5
        assert snap.latest_evaluation.debate_balance_ratio == 7.5

    async def test_validation_errors(self) -> None:
        llm = _StubLLMClient()
        crit = _StubCritEngine()
        engine = MDTDebateEngine(llm_client=llm, crit_engine=crit, retriever=None)

        with pytest.raises(ValueError, match="symptoms"):
            await engine.start_session("   ")

        with pytest.raises(ValueError, match="rounds"):
            await engine.run_to_consensus("Fever", rounds=0)

        with pytest.raises(ValueError, match="Unsupported hitl_action"):
            await engine.resume_session("missing", "invalid_action")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="No active MDT session"):
            await engine.resume_session("does-not-exist", "continue")

        with pytest.raises(ValueError, match="No MDT session found"):
            await engine.get_session_state("does-not-exist")

    def test_crit_document_places_attending_chart_immediately_after_symptoms(self) -> None:
        turn = _make_doctor_turn(
            summary="SIBO remains the leading diagnosis.",
            reasoning="Detailed clinical reasoning. " * 200,
            differential=["SIBO"],
        )
        doc = _build_crit_evaluation_document(
            symptoms="Postprandial bloating and sulfur flatus",
            doctor_label="Dr. Primary",
            turn=turn,
            clinical_evidence_log=["Age 26, normal CBC and CRP, no weight loss"],
        )

        symptoms_idx = doc.index("Patient Symptoms:")
        chart_idx = doc.index("Confirmed Attending Chart Data:")
        summary_idx = doc.index("Dr. Primary's Summary:")
        reasoning_idx = doc.index("Dr. Primary's Clinical Reasoning:")
        assert symptoms_idx < chart_idx < summary_idx < reasoning_idx

    async def test_conceded_diagnoses_prompt_and_schema_exclude_opponent_diagnoses(self) -> None:
        field_desc = DoctorTurn.model_fields["conceded_diagnoses"].description or ""
        assert "YOUR OWN" in field_desc
        assert "opponent" in field_desc.lower()

        llm = _StubLLMClient()
        crit = _StubCritEngine()
        engine = MDTDebateEngine(llm_client=llm, crit_engine=crit, retriever=None)
        await engine.start_session("Postprandial bloating", thread_id="case-conceded-clarity")

        turn_calls = [c for c in llm.calls if c["response_model"] is DoctorTurn]
        assert len(turn_calls) == 2
        for call in turn_calls:
            assert "YOUR OWN" in call["user"]
            assert "NEVER list your opponent's diagnoses" in call["user"]

    async def test_round_one_empty_rebuttal_and_relevant_only_citation_prompts(self) -> None:
        llm = _StubLLMClient()
        crit = _StubCritEngine()
        retriever = _StubRetriever()
        engine = MDTDebateEngine(llm_client=llm, crit_engine=crit, retriever=retriever)

        await engine.start_session(
            "58yo with crushing substernal chest pain radiating to the left arm",
            thread_id="case-r1-prompts",
        )

        round1_turns = [c for c in llm.calls if c["response_model"] is DoctorTurn]
        assert len(round1_turns) == 2
        for call in round1_turns:
            assert 'empty string `""` for `rebuttal`' in call["user"]
            assert "YOUR OPPONENT'S PREVIOUS POSITION" not in call["user"]
            assert "ONLY when a retrieved passage is genuinely relevant" in call["user"]
            assert "return `citations=[]`" in call["user"]

        await engine.resume_session("case-r1-prompts", "continue")
        round2_turns = [c for c in llm.calls if c["response_model"] is DoctorTurn][-2:]
        assert len(round2_turns) == 2
        for call in round2_turns:
            assert "YOUR OPPONENT'S PREVIOUS POSITION" in call["user"]
            assert 'empty string `""` for `rebuttal`' not in call["user"]
            assert "rebut your opponent's previous position" in call["user"]

    def test_graph_module_has_no_print_sleep_or_regex(self) -> None:
        graph_path = Path(__file__).resolve().parents[1] / "src" / "mdt_engine" / "graph.py"
        source = graph_path.read_text(encoding="utf-8")
        tree = ast.parse(source)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "re", "graph.py must not import regex `re`"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "re", "graph.py must not import from `re`"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id != "print", "graph.py must not call print()"
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr != "sleep", "graph.py must not call sleep()"
