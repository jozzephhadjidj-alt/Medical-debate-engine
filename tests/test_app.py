"""Offline unit and Streamlit AppTest tests for app.py."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from mdt_engine.graph import NodeTelemetry, SessionSnapshot
from mdt_engine.llm_client import TokenUsage
from mdt_engine.rag import INGEST_COMMAND, KnowledgeBaseNotFoundError, MedicalRetriever
from mdt_engine.schemas import (
    ArgumentValidation,
    ConsensusReport,
    CritBreakdown,
    DifferentialItem,
    DiscussionEntry,
    DoctorTurn,
    HitlAction,
    InitialDifferential,
    PrioritizedDiagnosis,
    RetrievedChunk,
    RoundEvaluation,
)

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _load_app_module() -> Any:
    spec = importlib.util.spec_from_file_location("mdt_ui_app", APP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ui_app = _load_app_module()


def _make_crit(claim: str, score: float) -> CritBreakdown:
    return CritBreakdown(
        claim=claim,
        supporting_validations=[
            ArgumentValidation(
                reason="Aligns with postprandial symptom timing",
                argument_type="supporting",
                gamma=8,
                theta=8,
                justification="Strong clinical correlation with presentation.",
            )
        ],
        counter_validations=[
            ArgumentValidation(
                reason="Requires confirmatory breath testing",
                argument_type="counter",
                gamma=4,
                theta=7,
                justification="Diagnostic certainty awaits objective testing.",
            )
        ],
        supporting_score=score,
        counter_penalty=0.5,
        final_score=score,
    )


def _make_snapshot(
    *,
    thread_id: str = "thread-test-1234",
    current_round: int = 1,
    is_complete: bool = False,
    clinical_evidence_log: list[str] | None = None,
    include_consensus: bool = False,
) -> SessionSnapshot:
    primary_diff = InitialDifferential(
        philosophy="occam",
        summary="Postprandial bloating and sulfur flatus strongly favor SIBO or GERD.",
        diagnoses=[
            DifferentialItem(
                diagnosis="Small Intestinal Bacterial Overgrowth (SIBO)",
                symptom_fit="Explains rapid postprandial bloating, sulfur flatus, and brain fog.",
                key_diagnostic_test="Hydrogen-methane-H2S lactulose breath test",
            )
        ],
    )
    alt_diff = InitialDifferential(
        philosophy="hickam",
        summary="Consider gastroparesis or chronic mesenteric ischemia as atypical mimics.",
        diagnoses=[
            DifferentialItem(
                diagnosis="Gastroparesis",
                symptom_fit="Delayed gastric emptying worsens postprandial fullness and reflux.",
                key_diagnostic_test="4-hour gastric emptying scintigraphy",
            )
        ],
    )
    primary_turn = DoctorTurn(
        summary="SIBO remains the leading unifying diagnosis with non-invasive breath testing first.",
        clinical_reasoning="Hydrogen sulfide SIBO accounts for rotten-egg flatus and bloating [Source 1].",
        rebuttal="Vascular ischemia is exceedingly unlikely without weight loss or risk factors.",
        recommended_next_steps=[
            "Order non-invasive hydrogen/methane/H2S breath test",
            "Screen for celiac serology and H. pylori stool antigen",
        ],
        citations=["[Source 1] Small Intestinal Bacterial Overgrowth"],
        current_differential=["Small Intestinal Bacterial Overgrowth (SIBO)", "GERD"],
        conceded_diagnoses=["Acute Gastroenteritis"],
    )
    alt_turn = DoctorTurn(
        summary="Track atypical motility and mucosal causes alongside SIBO.",
        clinical_reasoning="Co-existing food intolerance and delayed gastric emptying warrant monitoring [Source 1].",
        rebuttal="SIBO alone may coexist with celiac disease or motility dysfunction.",
        recommended_next_steps=["Assess red-flag symptoms and obtain basic metabolic panel"],
        citations=["[Source 1] Small Intestinal Bacterial Overgrowth"],
        current_differential=["Gastroparesis", "Celiac Disease"],
        conceded_diagnoses=[],
    )
    round_eval = RoundEvaluation(
        round_number=current_round - 1,
        primary_crit=_make_crit("SIBO unifies postprandial bloating and sulfur flatus.", 8.2),
        alternative_crit=_make_crit("Gastroparesis and mucosal disease must be tracked.", 6.8),
        debate_balance_ratio=5.47,
    )
    discussion = [
        DiscussionEntry(
            role="Moderator",
            entry_type="case_presentation",
            round_number=0,
            message="MDT Case Presentation — Patient Symptoms:\nPostprandial bloating and brain fog",
        ),
        DiscussionEntry(
            role="Dr. Primary",
            entry_type="initial_differential",
            round_number=0,
            initial_differential=primary_diff,
        ),
        DiscussionEntry(
            role="Dr. Alternative",
            entry_type="initial_differential",
            round_number=0,
            initial_differential=alt_diff,
        ),
        DiscussionEntry(
            role="Dr. Primary",
            entry_type="doctor_turn",
            round_number=current_round - 1,
            doctor_turn=primary_turn,
        ),
        DiscussionEntry(
            role="Dr. Alternative",
            entry_type="doctor_turn",
            round_number=current_round - 1,
            doctor_turn=alt_turn,
        ),
        DiscussionEntry(
            role="CRIT Evaluator",
            entry_type="crit_evaluation",
            round_number=current_round - 1,
            round_evaluation=round_eval,
        ),
    ]

    consensus: ConsensusReport | None = None
    if include_consensus:
        consensus = ConsensusReport(
            executive_summary=(
                "The MDT prioritizes non-invasive evaluation for SIBO and celiac disease while "
                "keeping rare vascular etiologies in a low-probability safety-net tier."
            ),
            prioritized_differential=[
                PrioritizedDiagnosis(
                    diagnosis="Small Intestinal Bacterial Overgrowth (SIBO)",
                    likelihood="High",
                    clinical_rationale="High prevalence and classic sulfur flatus + bloating fit.",
                    recommended_next_step="Order non-invasive breath testing and baseline labs.",
                ),
                PrioritizedDiagnosis(
                    diagnosis="Celiac Disease",
                    likelihood="Medium",
                    clinical_rationale="Explains bloating, food intolerances, and fatigue.",
                    recommended_next_step="Check tTG-IgA and total serum IgA.",
                ),
                PrioritizedDiagnosis(
                    diagnosis="Chronic Mesenteric Ischemia",
                    likelihood="Must-exclude",
                    clinical_rationale="Low pre-test probability in a young patient without weight loss.",
                    recommended_next_step="Escalate to vascular imaging only if red flags develop.",
                ),
            ],
            recommended_immediate_action=(
                "Perform focused GI exam and non-invasive first-line labs (CBC, CRP, celiac panel) "
                "plus breath testing for SIBO."
            ),
            unresolved_disagreements=["Optimal timing of gastric emptying testing if breath test is negative."],
        )
        discussion.append(
            DiscussionEntry(
                role="MDT Consensus",
                entry_type="consensus_report",
                round_number=current_round,
                consensus_report=consensus,
            )
        )

    chunks = [
        RetrievedChunk(
            source_id="medline-sibo-01",
            title="Small Intestinal Bacterial Overgrowth",
            source="MedlinePlus",
            content=(
                "Small intestinal bacterial overgrowth causes postprandial bloating, "
                "gas, malabsorption, and food intolerances. Non-invasive breath testing "
                "is the standard initial diagnostic tool."
            ),
            score=0.91,
        )
    ]

    return SessionSnapshot(
        thread_id=thread_id,
        symptoms="Postprandial bloating and brain fog",
        current_round=current_round,
        is_complete=is_complete,
        next_nodes=() if is_complete else ("human_review",),
        primary_differential=primary_diff,
        alternative_differential=alt_diff,
        primary_diagnoses=["Small Intestinal Bacterial Overgrowth (SIBO)", "GERD"],
        alternative_diagnoses=["Gastroparesis", "Celiac Disease"],
        retrieved_chunks=chunks,
        discussion=discussion,
        evaluations=[round_eval],
        latest_evaluation=round_eval,
        crit_score=5.47,
        previous_crit_score=0.0,
        consensus_report=consensus,
        clinical_evidence_log=clinical_evidence_log or [],
        token_usage=TokenUsage(
            prompt_tokens=1200,
            completion_tokens=450,
            total_tokens=1650,
            latency_ms=1450.0,
        ),
        node_telemetry=[
            NodeTelemetry(
                node="initialize_diagnoses",
                round_number=0,
                latency_ms=520.0,
                usage=TokenUsage(prompt_tokens=400, completion_tokens=150, total_tokens=550),
            ),
            NodeTelemetry(
                node="retrieve_medical_info",
                round_number=0,
                latency_ms=110.0,
                usage=TokenUsage(),
            ),
            NodeTelemetry(
                node="generate_arguments",
                round_number=0,
                latency_ms=820.0,
                usage=TokenUsage(prompt_tokens=800, completion_tokens=300, total_tokens=1100),
            ),
        ],
        total_latency_ms=1450.0,
    )


class _FakeRetriever:
    def __init__(self, *, missing: bool = False, count: int = 42) -> None:
        self._missing = missing
        self._count = count
        self.health_checks = 0

    def check_health(self) -> int:
        self.health_checks += 1
        if self._missing:
            raise KnowledgeBaseNotFoundError()
        return self._count


class _FakeMDTDebateEngine:
    """Offline stand-in for MDTDebateEngine recording all calls and HITL actions."""

    def __init__(self, *, missing_kb: bool = False) -> None:
        self.retriever = _FakeRetriever(missing=missing_kb)
        self.started_calls: list[tuple[str, str | None]] = []
        self.resumed_calls: list[tuple[str, HitlAction, str]] = []
        self._round = 1
        self._evidence: list[str] = []

    async def start_session(
        self,
        symptoms: str,
        thread_id: str | None = None,
    ) -> SessionSnapshot:
        self.started_calls.append((symptoms, thread_id))
        self._round = 1
        return _make_snapshot(thread_id=thread_id or "thread-1", current_round=1)

    async def resume_session(
        self,
        thread_id: str,
        hitl_action: HitlAction,
        attending_guidance: str = "",
    ) -> SessionSnapshot:
        self.resumed_calls.append((thread_id, hitl_action, attending_guidance))
        if attending_guidance:
            self._evidence.append(attending_guidance)
        if hitl_action == "force_consensus":
            return _make_snapshot(
                thread_id=thread_id,
                current_round=self._round,
                is_complete=True,
                clinical_evidence_log=list(self._evidence),
                include_consensus=True,
            )
        self._round += 1
        return _make_snapshot(
            thread_id=thread_id,
            current_round=self._round,
            is_complete=False,
            clinical_evidence_log=list(self._evidence),
        )


# ============================================================================
# PURE HELPER & ASYNC RUNNER UNIT TESTS
# ============================================================================


def test_app_has_zero_regex_imports() -> None:
    """RULES.md forbids regex parsing of LLM outputs in app.py."""
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    assert "re" not in imported_modules


def test_persistent_async_runner_reuses_same_loop_across_reruns() -> None:
    """Multiple sequential calls share one live event loop and loop-bound primitives."""
    runner = ui_app.PersistentAsyncRunner()
    try:
        lock_holder: dict[str, asyncio.Lock] = {}

        async def first_rerun() -> asyncio.AbstractEventLoop:
            lock_holder["lock"] = asyncio.Lock()
            async with lock_holder["lock"]:
                await asyncio.sleep(0)
            return asyncio.get_running_loop()

        async def second_rerun() -> asyncio.AbstractEventLoop:
            async with lock_holder["lock"]:
                await asyncio.sleep(0)
            return asyncio.get_running_loop()

        loop_1 = runner.run(first_rerun())
        loop_2 = runner.run(second_rerun())
        assert loop_1 is loop_2
        assert not loop_1.is_closed()
    finally:
        runner.close()


def test_check_knowledge_base_status_missing_directory(tmp_path: Path) -> None:
    retriever = MedicalRetriever(persist_dir=tmp_path / "nonexistent_chroma")
    ok, message = ui_app.check_knowledge_base_status(retriever)
    assert not ok
    assert INGEST_COMMAND in message


def test_check_knowledge_base_status_uses_public_check_health() -> None:
    healthy = _FakeRetriever(missing=False, count=128)
    ok, message = ui_app.check_knowledge_base_status(healthy)
    assert ok
    assert healthy.health_checks == 1
    assert "128" in message

    missing = _FakeRetriever(missing=True)
    ok_missing, err_msg = ui_app.check_knowledge_base_status(missing)
    assert not ok_missing
    assert missing.health_checks == 1
    assert INGEST_COMMAND in err_msg


def test_get_engine_runtime_uses_default_llm_client_settings() -> None:
    st.cache_resource.clear()
    fake_engine = _FakeMDTDebateEngine(missing_kb=False)
    with (
        patch("mdt_engine.llm_client.LLMClient") as llm_cls,
        patch("mdt_engine.graph.MDTDebateEngine", return_value=fake_engine),
    ):
        runtime = ui_app.get_engine_runtime()
        try:
            llm_cls.assert_called_once()
            _, kwargs = llm_cls.call_args
            assert set(kwargs) == {"settings"}
        finally:
            runtime.runner.close()
    st.cache_resource.clear()


def test_check_knowledge_base_status_disabled_retriever() -> None:
    ok, message = ui_app.check_knowledge_base_status(None)
    assert ok
    assert "disabled" in message.lower()


def test_partition_differential_tiers() -> None:
    items = [
        PrioritizedDiagnosis(
            diagnosis="SIBO",
            likelihood="High",
            clinical_rationale="Common postprandial cause.",
            recommended_next_step="Breath test.",
        ),
        PrioritizedDiagnosis(
            diagnosis="Celiac Disease",
            likelihood="Medium",
            clinical_rationale="Explains intolerances.",
            recommended_next_step="tTG-IgA.",
        ),
        PrioritizedDiagnosis(
            diagnosis="Mesenteric Ischemia",
            likelihood="Must-exclude",
            clinical_rationale="Low base rate without red flags.",
            recommended_next_step="Escalate only if severe weight loss.",
        ),
        PrioritizedDiagnosis(
            diagnosis="Carcinoid Syndrome",
            likelihood="Low",
            clinical_rationale="No flushing or secretory diarrhea.",
            recommended_next_step="No immediate testing.",
        ),
    ]
    initial, safety_net = ui_app.partition_differential_tiers(items)
    assert [item.diagnosis for item in initial] == ["SIBO", "Celiac Disease"]
    assert [item.diagnosis for item in safety_net] == ["Mesenteric Ischemia", "Carcinoid Syndrome"]


@pytest.mark.parametrize(
    ("ratio", "expected_fragment"),
    [
        (7.2, "Dr. Primary"),
        (5.0, "Balanced"),
        (3.1, "Dr. Alternative"),
    ],
)
def test_format_balance_label(ratio: float, expected_fragment: str) -> None:
    assert expected_fragment in ui_app.format_balance_label(ratio)


def test_validate_hitl_submission() -> None:
    assert ui_app.validate_hitl_submission("continue", "") == (True, None)
    assert ui_app.validate_hitl_submission("force_consensus", "") == (True, None)
    ok_steer, msg_steer = ui_app.validate_hitl_submission("steer", "   ")
    assert not ok_steer and msg_steer is not None
    ok_inject, msg_inject = ui_app.validate_hitl_submission("inject_evidence", "")
    assert not ok_inject and msg_inject is not None
    assert ui_app.validate_hitl_submission("inject_evidence", "Normal CBC") == (True, None)


def test_summarize_telemetry_and_truncate_excerpt() -> None:
    snapshot = _make_snapshot()
    summary = ui_app.summarize_telemetry(snapshot)
    assert summary["total_tokens"] == 1650
    assert summary["prompt_tokens"] == 1200
    assert summary["completion_tokens"] == 450
    assert summary["total_latency_ms"] == 1450.0
    assert len(summary["node_rows"]) == 3
    assert ui_app.truncate_excerpt("Short text", max_chars=50) == "Short text"
    excerpt = ui_app.truncate_excerpt("word " * 100, max_chars=40)
    assert excerpt.endswith("...")
    assert len(excerpt) <= 43


# ============================================================================
# STREAMLIT APPTEST UI INTEGRATION TESTS (OFFLINE MOCKED ENGINE)
# ============================================================================


def test_apptest_idle_disclaimer_and_missing_kb_alert() -> None:
    st.cache_resource.clear()
    fake_engine = _FakeMDTDebateEngine(missing_kb=True)

    with (
        patch("mdt_engine.llm_client.LLMClient"),
        patch("mdt_engine.graph.MDTDebateEngine", return_value=fake_engine),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
        assert not at.exception
        assert any(
            ui_app.DISCLAIMER_BODY in warning.value for warning in at.warning
        )
        assert any(INGEST_COMMAND in err.value for err in at.error)

    st.cache_resource.clear()


def test_apptest_full_workflow_and_all_four_hitl_actions() -> None:
    st.cache_resource.clear()
    fake_engine = _FakeMDTDebateEngine(missing_kb=False)

    with (
        patch("mdt_engine.llm_client.LLMClient"),
        patch("mdt_engine.graph.MDTDebateEngine", return_value=fake_engine),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
        assert not at.exception

        # Start debate via symptom intake form
        at.text_area(key="symptoms_input").set_value("Postprandial bloating and brain fog")
        at.form_submit_button[0].click().run()
        assert not at.exception
        assert len(fake_engine.started_calls) == 1

        # Verify transparent CRIT metrics (all 3 displayed separately)
        metric_labels = {metric.label for metric in at.metric}
        assert "Dr. Primary Raw CRIT (0–10)" in metric_labels
        assert "Dr. Alternative Raw CRIT (0–10)" in metric_labels
        assert "Debate Balance Ratio" in metric_labels

        # Verify RAG context expander renders retrieved chunks
        rag_expanders = [exp for exp in at.expander if "Cited Literature (RAG Context)" in exp.label]
        assert len(rag_expanders) == 1

        # Action 1: continue
        at.button(key="hitl_continue").click().run()
        assert not at.exception
        assert fake_engine.resumed_calls[-1][1:] == ("continue", "")

        # Action 2: steer validation on blank input, then valid steer
        at.button(key="hitl_steer").click().run()
        assert not at.exception
        assert len(fake_engine.resumed_calls) == 1
        at.text_area(key="attending_guidance_input").set_value("Focus on breath testing")
        at.button(key="hitl_steer").click().run()
        assert not at.exception
        assert fake_engine.resumed_calls[-1][1:] == ("steer", "Focus on breath testing")

        # Action 3: inject_evidence
        at.text_area(key="attending_guidance_input").set_value("Normal CBC, normal CRP, age 26")
        at.button(key="hitl_inject_evidence").click().run()
        assert not at.exception
        assert fake_engine.resumed_calls[-1][1:] == (
            "inject_evidence",
            "Normal CBC, normal CRP, age 26",
        )

        # Action 4: force_consensus
        at.button(key="hitl_force_consensus").click().run()
        assert not at.exception
        assert fake_engine.resumed_calls[-1][1:] == ("force_consensus", "")
        assert any("MDT Consensus" in s.value or "Consensus Report" in s.value for s in at.success)

    st.cache_resource.clear()
