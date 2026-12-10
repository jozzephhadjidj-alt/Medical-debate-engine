"""Async LangGraph Multidisciplinary Team (MDT) debate orchestrator."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
import uuid
from collections.abc import Sequence
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, StateGraph
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, Field

from mdt_engine.config import Settings, get_settings
from mdt_engine.crit import CritEngine
from mdt_engine.llm_client import LLMClient, TokenUsage
from mdt_engine.rag import KnowledgeBaseNotFoundError, MedicalRetriever, format_context_for_prompt
from mdt_engine.schemas import (
    ConsensusReport,
    CritBreakdown,
    DiscussionEntry,
    DoctorTurn,
    HitlAction,
    InitialDifferential,
    RetrievedChunk,
    RoundEvaluation,
)

logger = logging.getLogger(__name__)

_UNSET: Any = object()

VALID_HITL_ACTIONS: frozenset[str] = frozenset(
    {"continue", "steer", "inject_evidence", "force_consensus"}
)

PRIMARY_ROLE_NAME = "Dr. Primary (The Generalist)"
PRIMARY_PHILOSOPHY = (
    "Occam's Razor — seek the single most probable common diagnosis that unifies the patient's symptoms"
)
ALTERNATIVE_ROLE_NAME = "Dr. Alternative (The Zebra Hunter)"
ALTERNATIVE_PHILOSOPHY = (
    "Hickam's Dictum — the patient can have multiple conditions, and rare or dangerous "
    "diagnoses must never be overlooked"
)

CONSENSUS_SYSTEM_PROMPT = (
    "You are the Chair of a Multidisciplinary Team (MDT) medical board. "
    "Synthesize the competing Occam's Razor (Dr. Primary) and Hickam's Dictum (Dr. Alternative) "
    "clinical arguments into one calibrated, evidence-based MDT Consensus Report.\n\n"
    "CLINICAL CALIBRATION RULES (MANDATORY):\n"
    "1. Base-Rate & Prevalence Calibration: Weigh epidemiological base-rate and pre-test "
    "probability carefully against acute red-flag criteria.\n"
    "2. Avoid Zebra Alarmism in Immediate Actions: Do NOT recommend invasive, high-radiation, "
    "or emergency specialized imaging (such as CTA, MRA, catheter angiography, or invasive biopsy "
    "for a rare vascular or zebra condition) as the #1 recommended_immediate_action unless explicit "
    "red-flag symptoms or confirmed Attending Chart data directly justify urgent exclusion.\n"
    "3. Stepwise Diagnostic Triage: Prioritize high-probability, non-invasive, high-yield initial "
    "workups first (focused examination, first-line labs, and standard non-invasive diagnostics).\n"
    "4. Safety-Net Tiering: Place low-probability / high-acuity zebras clearly in a safety-net "
    "or rule-out tier (`Must-exclude` or `Low` likelihood) with clear escalation criteria.\n"
    "5. Authoritative Chart Integration: Reconcile all confirmed Attending Physician Chart data "
    "and ground clinical claims in retrieved `[Source N]` literature citations only when a "
    "retrieved passage is genuinely relevant."
)


class NodeTelemetry(BaseModel):
    """Per-node wall-clock latency and token consumption telemetry."""

    model_config = ConfigDict(extra="forbid")

    node: str = Field(..., min_length=1, description="LangGraph node name.")
    round_number: int = Field(default=0, ge=0, description="Debate round when the node executed.")
    latency_ms: float = Field(..., ge=0.0, description="Wall-clock execution time in milliseconds.")
    usage: TokenUsage = Field(
        default_factory=TokenUsage,
        description="Aggregated LLM token usage incurred inside this node invocation.",
    )


class MedicalGraphState(TypedDict):
    """Typed LangGraph state for the structured MDT debate workflow."""

    symptoms: str
    contentiousness: int
    primary_differential: InitialDifferential | None
    alternative_differential: InitialDifferential | None
    primary_diagnoses: list[str]
    alternative_diagnoses: list[str]
    retrieved_chunks: list[RetrievedChunk]
    discussion: list[DiscussionEntry]
    latest_primary_turn: DoctorTurn | None
    latest_alternative_turn: DoctorTurn | None
    evaluations: list[RoundEvaluation]
    crit_score: float
    previous_crit_score: float
    consensus_report: ConsensusReport | None
    current_round: int
    attending_guidance: str
    hitl_action: HitlAction
    clinical_evidence_log: list[str]
    token_usage: TokenUsage
    node_telemetry: list[NodeTelemetry]


class SessionSnapshot(BaseModel):
    """Structured snapshot returned to UI and benchmark callers after each engine step."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(..., min_length=1)
    symptoms: str = Field(..., min_length=1)
    current_round: int = Field(..., ge=0)
    is_complete: bool
    next_nodes: tuple[str, ...] = Field(default_factory=tuple)
    primary_differential: InitialDifferential | None = None
    alternative_differential: InitialDifferential | None = None
    primary_diagnoses: list[str] = Field(default_factory=list)
    alternative_diagnoses: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    discussion: list[DiscussionEntry] = Field(default_factory=list)
    evaluations: list[RoundEvaluation] = Field(default_factory=list)
    latest_evaluation: RoundEvaluation | None = None
    crit_score: float = Field(default=0.0, ge=0.0, le=10.0)
    previous_crit_score: float = Field(default=0.0, ge=0.0, le=10.0)
    consensus_report: ConsensusReport | None = None
    clinical_evidence_log: list[str] = Field(default_factory=list)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    node_telemetry: list[NodeTelemetry] = Field(default_factory=list)
    total_latency_ms: float = Field(default=0.0, ge=0.0)


def compute_debate_balance_ratio(primary_score: float, alternative_score: float) -> float:
    """Compute the 0-10 Tug-of-War debate balance ratio with a 5.0 deadlock fallback."""
    total = primary_score + alternative_score
    if total <= 0.0:
        return 5.0
    ratio = (primary_score / total) * 10.0
    return round(max(0.0, min(10.0, ratio)), 2)


_ALLOWED_MSGPACK_MODULES: tuple[tuple[str, str], ...] = (
    ("mdt_engine.graph", "NodeTelemetry"),
    ("mdt_engine.llm_client", "TokenUsage"),
    ("mdt_engine.schemas", "ArgumentValidation"),
    ("mdt_engine.schemas", "ConsensusReport"),
    ("mdt_engine.schemas", "CritBreakdown"),
    ("mdt_engine.schemas", "DifferentialItem"),
    ("mdt_engine.schemas", "DiscussionEntry"),
    ("mdt_engine.schemas", "DoctorTurn"),
    ("mdt_engine.schemas", "InitialDifferential"),
    ("mdt_engine.schemas", "PrioritizedDiagnosis"),
    ("mdt_engine.schemas", "RetrievedChunk"),
    ("mdt_engine.schemas", "RoundEvaluation"),
)


def _build_default_checkpointer() -> MemorySaver:
    """Create a MemorySaver with explicit msgpack allowlisting for MDT Pydantic schemas."""
    serde = JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES)
    return MemorySaver(serde=serde)


def _format_patient_chart(clinical_evidence_log: Sequence[str]) -> str:
    """Format the cumulative Attending Physician evidence log as an authoritative patient chart."""
    if not clinical_evidence_log:
        return ""
    entries = "\n".join(f"  {index}. {item}" for index, item in enumerate(clinical_evidence_log, 1))
    return (
        "\n============================================================\n"
        "PATIENT CHART — CONFIRMED CLINICAL DATA (Attending Physician)\n"
        "The following directives and clinical findings have been confirmed by the Attending "
        "Physician during this case. They are AUTHORITATIVE and CUMULATIVE.\n"
        "You MUST integrate ALL items into your reasoning and explicitly acknowledge them. "
        "If any item rules out a diagnosis from YOUR OWN active differential, move it to "
        "conceded_diagnoses and update current_differential accordingly.\n\n"
        f"{entries}\n"
        "============================================================\n"
    )


def _format_opponent_turn(opponent_role: str, turn: DoctorTurn) -> str:
    """Serialize a structured opponent DoctorTurn into a concise rebuttal context block."""
    differential = ", ".join(turn.current_differential)
    steps = "; ".join(turn.recommended_next_steps)
    citations = ", ".join(turn.citations) if turn.citations else "None cited"
    return (
        f"\nYOUR OPPONENT'S PREVIOUS POSITION ({opponent_role}):\n"
        f"- Summary: {turn.summary}\n"
        f"- Core Clinical Reasoning: {turn.clinical_reasoning}\n"
        f"- Defended Differential: {differential}\n"
        f"- Recommended Next Steps: {steps}\n"
        f"- Citations: {citations}\n"
        "You MUST directly address and rebut these points with clinical evidence.\n"
    )


def _build_crit_case_context(
    symptoms: str,
    clinical_evidence_log: Sequence[str],
) -> str:
    """Build compact patient symptoms and confirmed Attending Chart context for CRIT grounding."""
    sections = [f"Patient Symptoms:\n{symptoms}"]
    if clinical_evidence_log:
        sections.append(
            "Confirmed Attending Chart Data:\n"
            + "\n".join(f"- {item}" for item in clinical_evidence_log)
        )
    return "\n\n".join(sections)


def _build_crit_evaluation_document(
    symptoms: str,
    doctor_label: str,
    turn: DoctorTurn,
    clinical_evidence_log: Sequence[str],
) -> str:
    """Construct an isolated CRIT evaluation document directly from structured turn fields."""
    sections = [f"Patient Symptoms:\n{symptoms}"]
    if clinical_evidence_log:
        sections.append(
            "Confirmed Attending Chart Data:\n"
            + "\n".join(f"- {item}" for item in clinical_evidence_log)
        )
    sections.extend(
        [
            f"{doctor_label}'s Summary:\n{turn.summary}",
            f"{doctor_label}'s Clinical Reasoning:\n{turn.clinical_reasoning}",
        ]
    )
    if turn.rebuttal:
        sections.append(f"{doctor_label}'s Rebuttal:\n{turn.rebuttal}")
    sections.append(
        "Recommended Next Steps:\n" + "\n".join(f"- {step}" for step in turn.recommended_next_steps)
    )
    sections.append("Active Differential: " + ", ".join(turn.current_differential))
    if turn.conceded_diagnoses:
        sections.append("Conceded Diagnoses: " + ", ".join(turn.conceded_diagnoses))
    if turn.citations:
        sections.append("Literature Citations: " + ", ".join(turn.citations))
    return "\n\n".join(sections)


def _build_consensus_transcript(state: MedicalGraphState) -> str:
    """Format the structured debate history, CRIT evaluations, and chart for MDT Chair synthesis."""
    blocks: list[str] = []

    for entry in state["discussion"]:
        if entry.entry_type == "initial_differential" and entry.initial_differential is not None:
            diff = entry.initial_differential
            dx_lines = "\n".join(
                f"  - {item.diagnosis}: {item.symptom_fit} (Key test: {item.key_diagnostic_test})"
                for item in diff.diagnoses
            )
            blocks.append(
                f"--- {entry.role} (Phase 0 | {diff.philosophy}) ---\n"
                f"Summary: {diff.summary}\n"
                f"Initial Differential:\n{dx_lines}"
            )
        elif entry.entry_type == "doctor_turn" and entry.doctor_turn is not None:
            turn = entry.doctor_turn
            rebuttal_line = f"\nRebuttal: {turn.rebuttal}" if turn.rebuttal else ""
            conceded_line = (
                f"\nConceded Diagnoses: {', '.join(turn.conceded_diagnoses)}"
                if turn.conceded_diagnoses
                else ""
            )
            citations_line = (
                f"\nCitations: {', '.join(turn.citations)}" if turn.citations else ""
            )
            blocks.append(
                f"--- {entry.role} (Round {entry.round_number + 1}) ---\n"
                f"Summary: {turn.summary}\n"
                f"Clinical Reasoning: {turn.clinical_reasoning}"
                f"{rebuttal_line}\n"
                f"Active Differential: {', '.join(turn.current_differential)}"
                f"{conceded_line}\n"
                f"Recommended Next Steps: {'; '.join(turn.recommended_next_steps)}"
                f"{citations_line}"
            )
        elif entry.entry_type == "crit_evaluation" and entry.round_evaluation is not None:
            ev = entry.round_evaluation
            blocks.append(
                f"--- CRIT Evaluation (Round {ev.round_number + 1}) ---\n"
                f"Dr. Primary CRIT: {ev.primary_crit.final_score:.2f}/10 "
                f"(supporting={ev.primary_crit.supporting_score:.2f}, "
                f"counter_penalty={ev.primary_crit.counter_penalty:.2f})\n"
                f"Dr. Alternative CRIT: {ev.alternative_crit.final_score:.2f}/10 "
                f"(supporting={ev.alternative_crit.supporting_score:.2f}, "
                f"counter_penalty={ev.alternative_crit.counter_penalty:.2f})\n"
                f"Debate Balance Ratio: {ev.debate_balance_ratio:.2f}/10"
            )
        elif entry.entry_type == "attending_directive":
            blocks.append(
                f"--- ATTENDING PHYSICIAN DIRECTIVE ({entry.directive_action}) ---\n"
                f"{entry.message}"
            )

    return "\n\n".join(blocks)


def _snapshot_from_state(
    thread_id: str,
    values: dict[str, Any],
    next_nodes: tuple[str, ...],
) -> SessionSnapshot:
    """Build a validated SessionSnapshot from LangGraph checkpoint state."""
    evaluations: list[RoundEvaluation] = list(values.get("evaluations", []))
    node_telemetry: list[NodeTelemetry] = list(values.get("node_telemetry", []))
    total_latency_ms = round(sum(entry.latency_ms for entry in node_telemetry), 2)

    return SessionSnapshot(
        thread_id=thread_id,
        symptoms=values.get("symptoms", ""),
        current_round=values.get("current_round", 0),
        is_complete=len(next_nodes) == 0,
        next_nodes=next_nodes,
        primary_differential=values.get("primary_differential"),
        alternative_differential=values.get("alternative_differential"),
        primary_diagnoses=list(values.get("primary_diagnoses", [])),
        alternative_diagnoses=list(values.get("alternative_diagnoses", [])),
        retrieved_chunks=list(values.get("retrieved_chunks", [])),
        discussion=list(values.get("discussion", [])),
        evaluations=evaluations,
        latest_evaluation=evaluations[-1] if evaluations else None,
        crit_score=float(values.get("crit_score", 0.0)),
        previous_crit_score=float(values.get("previous_crit_score", 0.0)),
        consensus_report=values.get("consensus_report"),
        clinical_evidence_log=list(values.get("clinical_evidence_log", [])),
        token_usage=values.get("token_usage", TokenUsage()),
        node_telemetry=node_telemetry,
        total_latency_ms=total_latency_ms,
    )


class MDTDebateEngine:
    """Async LangGraph MDT Debate Engine with structured outputs, RAG citations, and HITL."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        crit_engine: CritEngine | None = None,
        retriever: MedicalRetriever | None = _UNSET,
        *,
        settings: Settings | None = None,
        contentiousness: int | None = None,
        rag_top_k: int = 5,
        checkpointer: Any | None = None,
    ) -> None:
        if rag_top_k < 1:
            raise ValueError("rag_top_k must be at least 1.")

        self.settings = settings or get_settings()
        self.contentiousness = (
            contentiousness
            if contentiousness is not None
            else self.settings.default_contentiousness
        )
        if not 0 <= self.contentiousness <= 100:
            raise ValueError("contentiousness must be between 0 and 100.")

        self.rag_top_k = rag_top_k
        self.llm = llm_client or LLMClient(settings=self.settings)
        self.crit = crit_engine or CritEngine(self.llm)
        self.retriever: MedicalRetriever | None = (
            MedicalRetriever() if retriever is _UNSET else retriever
        )
        self.checkpointer = (
            checkpointer if checkpointer is not None else _build_default_checkpointer()
        )
        self.workflow = self._build_workflow()

        logger.info(
            "Initialized MDTDebateEngine contentiousness=%d rag_top_k=%d retriever_enabled=%s",
            self.contentiousness,
            self.rag_top_k,
            self.retriever is not None,
        )

    def _build_workflow(self) -> Any:
        """Compile the LangGraph workflow with HITL checkpointing before human_review."""
        workflow = StateGraph(MedicalGraphState)

        workflow.add_node("initialize_diagnoses", self.initialize_diagnoses)
        workflow.add_node("retrieve_medical_info", self.retrieve_medical_info)
        workflow.add_node("generate_arguments", self.generate_arguments)
        workflow.add_node("human_review", self.human_review)
        workflow.add_node("generate_consensus", self.generate_consensus)

        workflow.set_entry_point("initialize_diagnoses")
        workflow.add_edge("initialize_diagnoses", "retrieve_medical_info")
        workflow.add_edge("retrieve_medical_info", "generate_arguments")
        workflow.add_edge("generate_arguments", "human_review")

        workflow.add_conditional_edges(
            "human_review",
            self.route_after_human,
            {
                "re_retrieve": "retrieve_medical_info",
                "next_round": "generate_arguments",
                "conclude": "generate_consensus",
            },
        )

        workflow.add_edge("generate_consensus", END)

        return workflow.compile(
            checkpointer=self.checkpointer,
            interrupt_before=["human_review"],
        )

    @staticmethod
    def _supports_case_context(fn: Any) -> bool:
        params = inspect.signature(fn).parameters
        return "case_context" in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )

    async def _evaluate_with_crit(
        self,
        document: str,
        *,
        case_context: str = "",
    ) -> tuple[CritBreakdown, TokenUsage]:
        """Run CritEngine and capture TokenUsage when supported by the critic implementation."""
        evaluate_with_usage = getattr(self.crit, "evaluate_with_usage", None)
        if callable(evaluate_with_usage):
            if self._supports_case_context(evaluate_with_usage):
                return await evaluate_with_usage(document, case_context=case_context)
            return await evaluate_with_usage(document)

        if self._supports_case_context(self.crit.evaluate):
            breakdown = await self.crit.evaluate(document, case_context=case_context)
        else:
            breakdown = await self.crit.evaluate(document)
        return breakdown, TokenUsage()

    async def _generate_initial_differential(
        self,
        symptoms: str,
        philosophy: Literal["occam", "hickam"],
        *,
        excluded_diagnoses: Sequence[str] = (),
    ) -> tuple[InitialDifferential, TokenUsage]:
        """Generate a Phase 0 structured InitialDifferential for one doctor persona."""
        if philosophy == "occam":
            role_name = PRIMARY_ROLE_NAME
            philosophy_desc = PRIMARY_PHILOSOPHY
            focus = (
                "3 to 5 common, statistically probable diagnoses that best unify the full "
                "symptom presentation"
            )
            exclusion_block = ""
        else:
            role_name = ALTERNATIVE_ROLE_NAME
            philosophy_desc = ALTERNATIVE_PHILOSOPHY
            focus = (
                "3 to 5 rare, dangerous, atypical, or easily overlooked diagnoses that a "
                "generalist might miss"
            )
            if excluded_diagnoses:
                claimed = "\n".join(f"  - {diagnosis}" for diagnosis in excluded_diagnoses)
                exclusion_block = (
                    "\nIMPORTANT — ZEBRA HUNTER EXCLUSION CONSTRAINT:\n"
                    "Dr. Primary has already claimed the following probable diagnoses:\n"
                    f"{claimed}\n"
                    "You MUST select completely DIFFERENT rare, dangerous, or atypical diagnoses "
                    "that mimic or explain these symptoms. Do NOT repeat any diagnosis from "
                    "Dr. Primary's list.\n"
                )
            else:
                exclusion_block = ""

        messages: list[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": (
                    f"You are {role_name}, applying {philosophy_desc}. "
                    f"Set philosophy to '{philosophy}'."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Analyze the following patient presentation and propose {focus}.\n"
                    f"{exclusion_block}\n"
                    f"Patient Symptoms:\n{symptoms}\n\n"
                    "For each candidate diagnosis, provide the condition name, how the symptoms "
                    "fit, and the single key diagnostic test to confirm or refute it."
                ),
            },
        ]

        response = await self.llm.generate_structured(messages, InitialDifferential)
        return response.parsed, response.usage

    async def _generate_doctor_turn(
        self,
        *,
        symptoms: str,
        diagnoses: Sequence[str],
        contentiousness: int,
        perspective: Literal["primary", "alternative"],
        retrieved_chunks: Sequence[RetrievedChunk],
        round_number: int,
        opponent_turn: DoctorTurn | None,
        clinical_evidence_log: Sequence[str],
    ) -> tuple[DoctorTurn, TokenUsage]:
        """Generate one structured DoctorTurn with grounded RAG citations and chart awareness."""
        if perspective == "primary":
            role_name = PRIMARY_ROLE_NAME
            philosophy = "Occam's Razor"
            stance = (
                "you believe the symptoms are best explained by a single, common unifying diagnosis"
            )
            opponent_role = "Dr. Alternative"
        else:
            role_name = ALTERNATIVE_ROLE_NAME
            philosophy = "Hickam's Dictum"
            stance = (
                "you believe the patient may have multiple conditions and that rare or dangerous "
                "diagnoses must always be actively considered"
            )
            opponent_role = "Dr. Primary"

        rag_context = format_context_for_prompt(retrieved_chunks)
        literature_block = ""
        if rag_context:
            literature_block = (
                "\nGROUNDED MEDICAL LITERATURE (cite inline using exact `[Source N]` tags ONLY when relevant):\n"
                f"{rag_context}\n\n"
                "CITATION RULES:\n"
                "- Cite supporting evidence inline with `[Source N]` inside `clinical_reasoning` "
                "and `rebuttal` ONLY when a retrieved passage is genuinely relevant to the "
                "patient's presentation or differential.\n"
                "- If NONE of the retrieved passages are clinically relevant to this patient's "
                "case, ignore them completely and return `citations=[]` — NEVER force or shoehorn "
                "unrelated passages into your reasoning.\n"
                "- Record each genuinely cited reference (e.g., `[Source 1] <Title>`) in `citations`.\n"
                "- Never invent a `[Source N]` number that is not listed above.\n"
            )

        is_opening_round = round_number == 0 or opponent_turn is None
        opponent_block = (
            ""
            if is_opening_round
            else _format_opponent_turn(opponent_role, opponent_turn)
        )
        rebuttal_instruction = (
            "- This is Round 1 (opening statement before seeing your opponent's turn): "
            'you MUST return an empty string `""` for `rebuttal` — do NOT invent or rebut '
            "a hypothetical opponent.\n"
            if is_opening_round
            else (
                "- Directly address and rebut your opponent's previous position in `rebuttal` "
                "with clinical evidence.\n"
            )
        )
        chart_block = _format_patient_chart(clinical_evidence_log)
        diagnosis_lines = "\n".join(f"  - {diagnosis}" for diagnosis in diagnoses)

        user_prompt = (
            f"You are {role_name} in Round {round_number + 1} of a live MDT clinical debate.\n"
            f"Clinical philosophy: {philosophy} — {stance}.\n"
            f"Contentiousness level: {contentiousness}% "
            "(100% = maximum clinical rigor and assertiveness; 0% = full deference).\n\n"
            f"Patient Symptoms:\n{symptoms}\n\n"
            f"Active diagnoses you are currently defending:\n{diagnosis_lines}\n"
            f"{literature_block}{opponent_block}{chart_block}\n"
            "Instructions:\n"
            "- Provide a punchy 2-3 sentence summary of your stance and top diagnosis.\n"
            "- Present detailed clinical reasoning grounded in symptoms, confirmed chart data, "
            "and `[Source N]` literature citations ONLY when a retrieved passage is genuinely "
            "relevant (otherwise ignore irrelevant chunks and return `citations=[]`).\n"
            f"{rebuttal_instruction}"
            "- Recommend concrete, clinically appropriate diagnostic next steps.\n"
            "- Update `current_differential` with ONLY surviving viable diagnoses from your "
            "position.\n"
            "- In `conceded_diagnoses`, list ONLY diagnoses dropped or ruled out from YOUR OWN "
            "previous active differential listed above — NEVER list your opponent's diagnoses "
            "(leave empty if none of your own diagnoses were dropped)."
        )

        messages: list[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": (
                    f"You are {role_name}. Apply {philosophy} rigorously. "
                    "Defend your clinical position with evidence and never capitulate without "
                    "sound clinical justification or authoritative Attending Chart findings."
                ),
            },
            {"role": "user", "content": user_prompt},
        ]

        response = await self.llm.generate_structured(messages, DoctorTurn)
        return response.parsed, response.usage

    # =========================================================================
    # LANGGRAPH NODES
    # =========================================================================

    async def initialize_diagnoses(self, state: MedicalGraphState) -> dict[str, Any]:
        """Phase 0: Generate Primary (Occam) first, then Alternative (Hickam) excluding Primary."""
        started_at = time.perf_counter()
        symptoms = state["symptoms"]

        primary_diff, primary_usage = await self._generate_initial_differential(
            symptoms,
            "occam",
        )
        primary_names = [item.diagnosis for item in primary_diff.diagnoses]

        alternative_diff, alternative_usage = await self._generate_initial_differential(
            symptoms,
            "hickam",
            excluded_diagnoses=primary_names,
        )
        alternative_names = [item.diagnosis for item in alternative_diff.diagnoses]

        discussion: list[DiscussionEntry] = [
            DiscussionEntry(
                role="Moderator",
                entry_type="case_presentation",
                round_number=0,
                message=f"MDT Case Presentation — Patient Symptoms:\n{symptoms}",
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
                initial_differential=alternative_diff,
            ),
        ]

        node_usage = primary_usage + alternative_usage
        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        telemetry = list(state.get("node_telemetry", []))
        telemetry.append(
            NodeTelemetry(
                node="initialize_diagnoses",
                round_number=0,
                latency_ms=latency_ms,
                usage=node_usage,
            )
        )
        cumulative_usage = state.get("token_usage", TokenUsage()) + node_usage

        logger.info(
            "Node initialize_diagnoses complete primary_count=%d alternative_count=%d "
            "tokens=%d latency_ms=%.2f",
            len(primary_names),
            len(alternative_names),
            node_usage.total_tokens,
            latency_ms,
        )

        return {
            "primary_differential": primary_diff,
            "alternative_differential": alternative_diff,
            "primary_diagnoses": primary_names,
            "alternative_diagnoses": alternative_names,
            "discussion": discussion,
            "retrieved_chunks": [],
            "latest_primary_turn": None,
            "latest_alternative_turn": None,
            "evaluations": [],
            "crit_score": 0.0,
            "previous_crit_score": 0.0,
            "consensus_report": None,
            "current_round": 0,
            "attending_guidance": "",
            "hitl_action": "continue",
            "clinical_evidence_log": [],
            "token_usage": cumulative_usage,
            "node_telemetry": telemetry,
        }

    async def retrieve_medical_info(self, state: MedicalGraphState) -> dict[str, Any]:
        """Retrieve grounded medical chunks, logging any injected Attending evidence first."""
        started_at = time.perf_counter()
        current_round = state.get("current_round", 0)
        attending_guidance = state.get("attending_guidance", "").strip()
        discussion = list(state.get("discussion", []))
        clinical_evidence_log = list(state.get("clinical_evidence_log", []))

        if attending_guidance:
            clinical_evidence_log.append(attending_guidance)
            discussion.append(
                DiscussionEntry(
                    role="Attending",
                    entry_type="attending_directive",
                    round_number=current_round,
                    message=attending_guidance,
                    directive_action="inject_evidence",
                )
            )
            logger.info(
                "Logged inject_evidence directive round=%d chart_entries=%d",
                current_round,
                len(clinical_evidence_log),
            )

        retrieved_chunks: list[RetrievedChunk] = list(state.get("retrieved_chunks", []))
        if self.retriever is not None:
            all_diagnoses = state.get("primary_diagnoses", []) + state.get(
                "alternative_diagnoses", []
            )
            query_parts = [f"Patient symptoms: {state['symptoms']}"]
            if all_diagnoses:
                query_parts.append(f"Potential diagnoses: {', '.join(all_diagnoses)}")
            if attending_guidance:
                query_parts.append(f"New clinical evidence: {attending_guidance}")
            elif clinical_evidence_log:
                query_parts.append(f"Confirmed chart data: {'; '.join(clinical_evidence_log)}")
            query = ". ".join(query_parts)

            try:
                retrieved_chunks = await asyncio.to_thread(
                    self.retriever.retrieve, query, self.rag_top_k
                )
            except KnowledgeBaseNotFoundError as exc:
                logger.warning("Knowledge base unavailable during retrieval: %s", exc)
                retrieved_chunks = []
            except Exception:
                logger.exception("Unexpected error during medical RAG retrieval.")
        else:
            logger.debug("Retriever is disabled; skipping RAG lookup.")

        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        telemetry = list(state.get("node_telemetry", []))
        telemetry.append(
            NodeTelemetry(
                node="retrieve_medical_info",
                round_number=current_round,
                latency_ms=latency_ms,
                usage=TokenUsage(),
            )
        )

        logger.info(
            "Node retrieve_medical_info complete round=%d chunks=%d latency_ms=%.2f",
            current_round,
            len(retrieved_chunks),
            latency_ms,
        )

        return {
            "retrieved_chunks": retrieved_chunks,
            "discussion": discussion,
            "clinical_evidence_log": clinical_evidence_log,
            "attending_guidance": "",
            "node_telemetry": telemetry,
        }

    async def generate_arguments(self, state: MedicalGraphState) -> dict[str, Any]:
        """Run one structured debate round for both doctors followed by concurrent CRIT scoring."""
        started_at = time.perf_counter()
        current_round = state["current_round"]
        contentiousness = state["contentiousness"]
        symptoms = state["symptoms"]
        retrieved_chunks = state.get("retrieved_chunks", [])
        discussion = list(state["discussion"])
        clinical_evidence_log = list(state.get("clinical_evidence_log", []))
        evaluations = list(state.get("evaluations", []))

        pending_guidance = state.get("attending_guidance", "").strip()
        if pending_guidance:
            clinical_evidence_log.append(pending_guidance)
            discussion.append(
                DiscussionEntry(
                    role="Attending",
                    entry_type="attending_directive",
                    round_number=current_round,
                    message=pending_guidance,
                    directive_action="steer",
                )
            )
            logger.info(
                "Logged steer directive round=%d chart_entries=%d",
                current_round,
                len(clinical_evidence_log),
            )

        if current_round == 0:
            (primary_turn, primary_usage), (alternative_turn, alternative_usage) = (
                await asyncio.gather(
                    self._generate_doctor_turn(
                        symptoms=symptoms,
                        diagnoses=state["primary_diagnoses"],
                        contentiousness=contentiousness,
                        perspective="primary",
                        retrieved_chunks=retrieved_chunks,
                        round_number=current_round,
                        opponent_turn=None,
                        clinical_evidence_log=clinical_evidence_log,
                    ),
                    self._generate_doctor_turn(
                        symptoms=symptoms,
                        diagnoses=state["alternative_diagnoses"],
                        contentiousness=contentiousness,
                        perspective="alternative",
                        retrieved_chunks=retrieved_chunks,
                        round_number=current_round,
                        opponent_turn=None,
                        clinical_evidence_log=clinical_evidence_log,
                    ),
                )
            )
        else:
            primary_turn, primary_usage = await self._generate_doctor_turn(
                symptoms=symptoms,
                diagnoses=state["primary_diagnoses"],
                contentiousness=contentiousness,
                perspective="primary",
                retrieved_chunks=retrieved_chunks,
                round_number=current_round,
                opponent_turn=state.get("latest_alternative_turn"),
                clinical_evidence_log=clinical_evidence_log,
            )
            alternative_turn, alternative_usage = await self._generate_doctor_turn(
                symptoms=symptoms,
                diagnoses=state["alternative_diagnoses"],
                contentiousness=contentiousness,
                perspective="alternative",
                retrieved_chunks=retrieved_chunks,
                round_number=current_round,
                opponent_turn=primary_turn,
                clinical_evidence_log=clinical_evidence_log,
            )

        doc_primary = _build_crit_evaluation_document(
            symptoms, "Dr. Primary", primary_turn, clinical_evidence_log
        )
        doc_alternative = _build_crit_evaluation_document(
            symptoms, "Dr. Alternative", alternative_turn, clinical_evidence_log
        )
        case_context = _build_crit_case_context(symptoms, clinical_evidence_log)

        (primary_crit, primary_crit_usage), (alternative_crit, alt_crit_usage) = (
            await asyncio.gather(
                self._evaluate_with_crit(doc_primary, case_context=case_context),
                self._evaluate_with_crit(doc_alternative, case_context=case_context),
            )
        )

        balance_ratio = compute_debate_balance_ratio(
            primary_crit.final_score,
            alternative_crit.final_score,
        )
        round_eval = RoundEvaluation(
            round_number=current_round,
            primary_crit=primary_crit,
            alternative_crit=alternative_crit,
            debate_balance_ratio=balance_ratio,
        )
        evaluations.append(round_eval)

        discussion.extend(
            [
                DiscussionEntry(
                    role="Dr. Primary",
                    entry_type="doctor_turn",
                    round_number=current_round,
                    doctor_turn=primary_turn,
                ),
                DiscussionEntry(
                    role="Dr. Alternative",
                    entry_type="doctor_turn",
                    round_number=current_round,
                    doctor_turn=alternative_turn,
                ),
                DiscussionEntry(
                    role="CRIT Evaluator",
                    entry_type="crit_evaluation",
                    round_number=current_round,
                    round_evaluation=round_eval,
                ),
            ]
        )

        node_usage = primary_usage + alternative_usage + primary_crit_usage + alt_crit_usage
        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        telemetry = list(state.get("node_telemetry", []))
        telemetry.append(
            NodeTelemetry(
                node="generate_arguments",
                round_number=current_round,
                latency_ms=latency_ms,
                usage=node_usage,
            )
        )
        cumulative_usage = state.get("token_usage", TokenUsage()) + node_usage

        logger.info(
            "Node generate_arguments complete round=%d primary_crit=%.2f alternative_crit=%.2f "
            "balance_ratio=%.2f tokens=%d latency_ms=%.2f",
            current_round,
            primary_crit.final_score,
            alternative_crit.final_score,
            balance_ratio,
            node_usage.total_tokens,
            latency_ms,
        )

        return {
            "discussion": discussion,
            "latest_primary_turn": primary_turn,
            "latest_alternative_turn": alternative_turn,
            "primary_diagnoses": list(primary_turn.current_differential),
            "alternative_diagnoses": list(alternative_turn.current_differential),
            "evaluations": evaluations,
            "previous_crit_score": state.get("crit_score", 0.0),
            "crit_score": balance_ratio,
            "current_round": current_round + 1,
            "attending_guidance": "",
            "hitl_action": "continue",
            "clinical_evidence_log": clinical_evidence_log,
            "token_usage": cumulative_usage,
            "node_telemetry": telemetry,
        }

    async def human_review(self, state: MedicalGraphState) -> dict[str, Any]:
        """HITL pass-through node executed immediately after the Attending resumes the graph."""
        started_at = time.perf_counter()
        hitl_action = state.get("hitl_action", "continue")
        current_round = state.get("current_round", 0)
        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)

        telemetry = list(state.get("node_telemetry", []))
        telemetry.append(
            NodeTelemetry(
                node="human_review",
                round_number=current_round,
                latency_ms=latency_ms,
                usage=TokenUsage(),
            )
        )

        logger.info(
            "Node human_review complete round=%d hitl_action=%s latency_ms=%.2f",
            current_round,
            hitl_action,
            latency_ms,
        )
        return {"node_telemetry": telemetry}

    def route_after_human(
        self, state: MedicalGraphState
    ) -> Literal["next_round", "re_retrieve", "conclude"]:
        """Route cleanly after Attending Physician input across all 4 HITL actions."""
        hitl_action = state.get("hitl_action", "continue")
        if hitl_action not in VALID_HITL_ACTIONS:
            raise ValueError(
                f"Unsupported hitl_action={hitl_action!r}. "
                f"Expected one of {sorted(VALID_HITL_ACTIONS)}."
            )

        logger.info(
            "Routing after human_review action=%s round=%d balance_ratio=%.2f",
            hitl_action,
            state.get("current_round", 0),
            state.get("crit_score", 0.0),
        )

        if hitl_action == "force_consensus":
            return "conclude"
        if hitl_action == "inject_evidence":
            return "re_retrieve"
        return "next_round"

    async def generate_consensus(self, state: MedicalGraphState) -> dict[str, Any]:
        """Terminal node: synthesize a calibrated, base-rate-aware MDT ConsensusReport."""
        started_at = time.perf_counter()
        current_round = state.get("current_round", 0)
        symptoms = state["symptoms"]
        transcript = _build_consensus_transcript(state)
        chart_block = _format_patient_chart(state.get("clinical_evidence_log", []))
        rag_context = format_context_for_prompt(state.get("retrieved_chunks", []))
        literature_block = (
            f"\nRETRIEVED MEDICAL LITERATURE:\n{rag_context}\n" if rag_context else ""
        )

        user_prompt = (
            f"PATIENT SYMPTOMS:\n{symptoms}\n"
            f"{chart_block}"
            f"{literature_block}\n"
            f"FULL STRUCTURED MDT TRANSCRIPT:\n{transcript}\n\n"
            "TASK:\n"
            "Synthesize the Occam (Dr. Primary) and Hickam (Dr. Alternative) arguments into ONE "
            "unified, calibrated ConsensusReport.\n"
            "- Rank ALL surviving and safety-net diagnoses in `prioritized_differential` from "
            "most probable to safety-net rule-out.\n"
            "- Weigh disease base-rate/prevalence against acute red-flag criteria.\n"
            "- Ensure `recommended_immediate_action` prioritizes high-probability, non-invasive "
            "initial workup FIRST; do NOT place invasive emergency imaging (e.g., CTA/MRA for rare "
            "vascular zebras) as the #1 immediate action unless explicit red-flag symptoms or "
            "confirmed Attending Chart findings directly justify it.\n"
            "- Place rare/high-acuity zebras transparently in a `Must-exclude` or `Low` "
            "safety-net tier with concrete escalation triggers.\n"
            "- Capture any genuinely unresolved diagnostic tensions in `unresolved_disagreements`."
        )

        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": CONSENSUS_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        response = await self.llm.generate_structured(messages, ConsensusReport)
        report = response.parsed

        discussion = list(state["discussion"])
        discussion.append(
            DiscussionEntry(
                role="MDT Consensus",
                entry_type="consensus_report",
                round_number=current_round,
                consensus_report=report,
            )
        )

        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        telemetry = list(state.get("node_telemetry", []))
        telemetry.append(
            NodeTelemetry(
                node="generate_consensus",
                round_number=current_round,
                latency_ms=latency_ms,
                usage=response.usage,
            )
        )
        cumulative_usage = state.get("token_usage", TokenUsage()) + response.usage

        logger.info(
            "Node generate_consensus complete round=%d ranked_diagnoses=%d "
            "tokens=%d latency_ms=%.2f",
            current_round,
            len(report.prioritized_differential),
            response.usage.total_tokens,
            latency_ms,
        )

        return {
            "discussion": discussion,
            "consensus_report": report,
            "token_usage": cumulative_usage,
            "node_telemetry": telemetry,
        }

    # =========================================================================
    # PUBLIC ASYNC SESSION API
    # =========================================================================

    async def start_session(
        self,
        symptoms: str,
        thread_id: str | None = None,
    ) -> SessionSnapshot:
        """Start a new MDT debate session and pause before the first human_review."""
        cleaned_symptoms = symptoms.strip()
        if not cleaned_symptoms:
            raise ValueError("symptoms must be a non-empty string.")

        resolved_thread_id = thread_id.strip() if thread_id else str(uuid.uuid4())
        if not resolved_thread_id:
            raise ValueError("thread_id must be a non-empty string.")

        config = {"configurable": {"thread_id": resolved_thread_id}}
        initial_state: MedicalGraphState = {
            "symptoms": cleaned_symptoms,
            "contentiousness": self.contentiousness,
            "primary_differential": None,
            "alternative_differential": None,
            "primary_diagnoses": [],
            "alternative_diagnoses": [],
            "retrieved_chunks": [],
            "discussion": [],
            "latest_primary_turn": None,
            "latest_alternative_turn": None,
            "evaluations": [],
            "crit_score": 0.0,
            "previous_crit_score": 0.0,
            "consensus_report": None,
            "current_round": 0,
            "attending_guidance": "",
            "hitl_action": "continue",
            "clinical_evidence_log": [],
            "token_usage": TokenUsage(),
            "node_telemetry": [],
        }

        logger.info("Starting MDT debate session thread_id=%s", resolved_thread_id)
        await self.workflow.ainvoke(initial_state, config=config)
        snapshot = await self.workflow.aget_state(config)
        return _snapshot_from_state(
            resolved_thread_id,
            dict(snapshot.values),
            tuple(snapshot.next),
        )

    async def resume_session(
        self,
        thread_id: str,
        hitl_action: HitlAction,
        attending_guidance: str = "",
    ) -> SessionSnapshot:
        """Resume a paused MDT session with an Attending Physician action."""
        if hitl_action not in VALID_HITL_ACTIONS:
            raise ValueError(
                f"Unsupported hitl_action={hitl_action!r}. "
                f"Expected one of {sorted(VALID_HITL_ACTIONS)}."
            )

        config = {"configurable": {"thread_id": thread_id}}
        existing = await self.workflow.aget_state(config)
        if not existing.values:
            raise ValueError(f"No active MDT session found for thread_id={thread_id!r}.")
        if not existing.next:
            raise RuntimeError(f"MDT session thread_id={thread_id!r} is already complete.")

        cleaned_guidance = attending_guidance.strip()
        update: dict[str, Any] = {
            "hitl_action": hitl_action,
            "attending_guidance": cleaned_guidance,
        }

        logger.info(
            "Resuming MDT session thread_id=%s hitl_action=%s has_guidance=%s",
            thread_id,
            hitl_action,
            bool(cleaned_guidance),
        )
        await self.workflow.aupdate_state(config, update)
        await self.workflow.ainvoke(None, config=config)
        snapshot = await self.workflow.aget_state(config)
        return _snapshot_from_state(
            thread_id,
            dict(snapshot.values),
            tuple(snapshot.next),
        )

    async def get_session_state(self, thread_id: str) -> SessionSnapshot:
        """Read the current checkpointed snapshot of an existing session without advancing it."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await self.workflow.aget_state(config)
        if not snapshot.values:
            raise ValueError(f"No MDT session found for thread_id={thread_id!r}.")
        return _snapshot_from_state(
            thread_id,
            dict(snapshot.values),
            tuple(snapshot.next),
        )

    async def run_to_consensus(
        self,
        symptoms: str,
        rounds: int = 1,
        *,
        thread_id: str | None = None,
    ) -> SessionSnapshot:
        """Run a non-interactive MDT debate for `rounds` debate rounds, then synthesize consensus."""
        if rounds < 1:
            raise ValueError("rounds must be at least 1.")

        snapshot = await self.start_session(symptoms, thread_id=thread_id)
        for _ in range(rounds - 1):
            if snapshot.is_complete:
                break
            snapshot = await self.resume_session(snapshot.thread_id, "continue")

        if not snapshot.is_complete:
            snapshot = await self.resume_session(snapshot.thread_id, "force_consensus")

        return snapshot
