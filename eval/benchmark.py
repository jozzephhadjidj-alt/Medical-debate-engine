"""Checkpointed 3-mode clinical evaluation benchmark for the MDT Debate Engine.

Evaluates `baseline_single_llm`, `baseline_rag`, and `mdt_debate` on held-out
diagnostic clinical vignettes sampled deterministically from the `test` split
of `GBaker/MedQA-USMLE-4-options` (parquet-backed, no `trust_remote_code`).

Every completed `(case_id, mode)` run is persisted immediately to
`<output-dir>/runs.jsonl` so re-runs automatically resume without repeating
already-scored calls. Generates `<output-dir>/summary.md` and
`<output-dir>/benchmark_chart.png` reporting inference tokens separately from
LLM-as-judge tokens.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import random
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from mdt_engine.config import configure_logging, get_settings
from mdt_engine.graph import MDTDebateEngine
from mdt_engine.llm_client import LLMClient, TokenUsage
from mdt_engine.rag import KnowledgeBaseNotFoundError, MedicalRetriever, format_context_for_prompt

logger = logging.getLogger(__name__)

DEFAULT_DATASET_NAME = "GBaker/MedQA-USMLE-4-options"
DEFAULT_DATASET_SPLIT = "test"
DEFAULT_OUTPUT_DIR = Path("eval/results")

EvaluationMode = Literal["baseline_single_llm", "baseline_rag", "mdt_debate"]
ALL_MODES: tuple[EvaluationMode, ...] = (
    "baseline_single_llm",
    "baseline_rag",
    "mdt_debate",
)
MODE_LABELS: dict[EvaluationMode, str] = {
    "baseline_single_llm": "Single LLM",
    "baseline_rag": "Single LLM + RAG",
    "mdt_debate": "MDT Debate",
}

DIAGNOSIS_PROMPT_CUES: tuple[str, ...] = (
    "most likely diagnosis",
    "most probable diagnosis",
    "most likely underlying diagnosis",
    "most likely primary diagnosis",
)
EXCLUDED_QUESTION_CUES: tuple[str, ...] = (
    "next step in management",
    "most appropriate next step",
    "most appropriate treatment",
    "most appropriate therapy",
    "most appropriate pharmacotherapy",
    "mechanism of action",
    "drug of choice",
    "best initial test",
    "diagnostic test of choice",
    "confirmatory test",
    "most likely pathogen",
    "most likely organism",
    "most likely causal organism",
    "most likely artery",
    "most likely nerve",
    "most likely enzyme",
    "most likely receptor",
    "most likely gene",
    "most likely chromosome",
    "side effect",
    "adverse effect",
)
EXCLUDED_ANSWER_PREFIXES: tuple[str, ...] = (
    "administer ",
    "obtain ",
    "order ",
    "perform ",
    "reassure ",
    "refer ",
    "start ",
    "stop ",
    "tell ",
    "discontinue ",
)

JUDGE_SYSTEM_PROMPT = (
    "You are a board-certified medical grader evaluating diagnostic recall. "
    "Determine whether the candidate diagnoses match the ground-truth diagnosis.\n\n"
    "MATCHING RULES:\n"
    "- Count standard clinical synonyms, abbreviations, eponyms, and clinically "
    "equivalent phrasing as a match (e.g., 'MI' or 'STEMI' matches 'Acute myocardial "
    "infarction'; 'COPD' matches 'Chronic obstructive pulmonary disease'; "
    "'PCOS' matches 'Polycystic ovarian syndrome (PCOS)').\n"
    "- ASYMMETRIC SPECIFICITY (Broad Ground Truth -> Specific Prediction = MATCH): "
    "If the ground-truth MedQA label is a broad diagnostic category (e.g., 'Toxic exposure'), "
    "a clinically valid specific subtype or etiology that directly belongs to that category "
    "(e.g., 'Carbon monoxide poisoning') MUST count as a match.\n"
    "- ASYMMETRIC SPECIFICITY (Specific Ground Truth -> Broad Prediction = NO MATCH): "
    "Do NOT count an overly broad prediction (e.g., 'Infection' or 'Cancer') as a match "
    "for a specific ground-truth diagnosis (e.g., 'Biliary atresia'), and do NOT count "
    "merely related organ-system conditions as a match.\n"
    "- Set `top1_match=True` ONLY if candidate [1] matches the ground truth.\n"
    "- Set `top3_match=True` if ANY of candidates [1], [2], or [3] matches."
)


class _BenchmarkBaseModel(BaseModel):
    """Shared base schema enforcing closed fields and trimmed strings."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class BenchmarkCase(_BenchmarkBaseModel):
    """Single held-out diagnostic clinical vignette and ground-truth diagnosis."""

    case_id: str = Field(..., min_length=1)
    vignette: str = Field(..., min_length=1)
    ground_truth: str = Field(..., min_length=1)
    source_dataset: str = Field(default=DEFAULT_DATASET_NAME, min_length=1)
    split: str = Field(default=DEFAULT_DATASET_SPLIT, min_length=1)


class RankedDifferential(_BenchmarkBaseModel):
    """Structured Top-5 differential output for single-LLM and RAG baselines."""

    ranked_diagnoses: list[str] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="Ranked list of up to 5 differential diagnoses from most likely (#1) to least likely (#5).",
    )
    clinical_rationale: str = Field(
        ...,
        min_length=1,
        description="Concise clinical rationale supporting the top ranked diagnosis.",
    )
    citations: list[str] = Field(
        default_factory=list,
        description=(
            "Citations drawn ONLY from genuinely relevant retrieved medical literature; "
            "return [] when no retrieved literature applies or none was provided."
        ),
    )


class DiagnosisJudgeResult(_BenchmarkBaseModel):
    """Structured LLM-as-judge verdict comparing a ranked differential to ground truth."""

    top1_match: bool = Field(
        ...,
        description=(
            "True if rank #1 predicted diagnosis is clinically equivalent to or a standard "
            "synonym/abbreviation of the ground-truth diagnosis."
        ),
    )
    top3_match: bool = Field(
        ...,
        description=(
            "True if ANY of the top-3 predicted diagnoses (#1, #2, or #3) is clinically "
            "equivalent to or a standard synonym/abbreviation of the ground-truth diagnosis."
        ),
    )
    matched_diagnosis: str = Field(
        default="",
        description="The matching predicted diagnosis from the top-3 list, or empty string if unmatched.",
    )
    rationale: str = Field(
        ...,
        min_length=1,
        description="Brief 1-2 sentence clinical justification for the match verdict.",
    )

    @model_validator(mode="after")
    def _ensure_top1_implies_top3(self) -> DiagnosisJudgeResult:
        if self.top1_match and not self.top3_match:
            self.top3_match = True
        return self


class BenchmarkRunRecord(_BenchmarkBaseModel):
    """One checkpointed `(case_id, mode)` evaluation row stored in `runs.jsonl`."""

    case_id: str = Field(..., min_length=1)
    mode: EvaluationMode
    ground_truth: str = Field(..., min_length=1)
    predicted_differential: list[str] = Field(default_factory=list)
    top1_match: bool
    top3_match: bool
    matched_diagnosis: str = Field(default="")
    judge_rationale: str = Field(..., min_length=1)
    latency_seconds: float = Field(..., ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(
        default=0,
        ge=0,
        description="Mode inference tokens strictly excluding LLM-as-judge scoring tokens.",
    )
    judge_tokens: int = Field(
        default=0,
        ge=0,
        description="Tokens consumed by the separate LLM-as-judge scoring call.",
    )
    retrieved_chunks_count: int = Field(default=0, ge=0)
    model: str = Field(default="")
    timestamp_utc: str = Field(..., min_length=1)


class ModeSummary(_BenchmarkBaseModel):
    """Aggregated benchmark metrics for a single evaluation mode."""

    mode: EvaluationMode
    cases_evaluated: int = Field(..., ge=0)
    top1_hits: int = Field(..., ge=0)
    top3_hits: int = Field(..., ge=0)
    top1_recall: float = Field(..., ge=0.0, le=1.0)
    top3_recall: float = Field(..., ge=0.0, le=1.0)
    mean_latency_seconds: float = Field(..., ge=0.0)
    mean_inference_tokens: float = Field(..., ge=0.0)
    mean_judge_tokens: float = Field(..., ge=0.0)


def _clean_text(text: str) -> str:
    """Normalize irregular spacing and stray wrapping quotes in dataset strings."""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line).strip()
    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
        cleaned = cleaned[1:-1].strip()
    elif cleaned.endswith('"') and cleaned.count('"') == 1:
        cleaned = cleaned[:-1].strip()
    return cleaned


def _resolve_ground_truth(record: Mapping[str, Any]) -> str:
    """Extract the gold diagnosis string from a MedQA-style record."""
    direct = record.get("answer")
    if isinstance(direct, str) and direct.strip():
        return _clean_text(direct)

    options = record.get("options")
    answer_idx = record.get("answer_idx")
    if isinstance(options, Mapping) and answer_idx in options:
        value = options[answer_idx]
        if isinstance(value, str) and value.strip():
            return _clean_text(value)
    return ""


def is_diagnosis_record(record: Mapping[str, Any]) -> bool:
    """Return True when a dataset row is a clean diagnosis-focused clinical vignette."""
    raw_question = record.get("question")
    if not isinstance(raw_question, str) or not raw_question.strip():
        return False

    question = _clean_text(raw_question)
    q_lower = question.lower()
    if not any(cue in q_lower for cue in DIAGNOSIS_PROMPT_CUES):
        return False
    if any(excluded in q_lower for excluded in EXCLUDED_QUESTION_CUES):
        return False

    answer = _resolve_ground_truth(record)
    if not answer or len(answer) > 100:
        return False

    answer_lower = answer.lower()
    if any(answer_lower.startswith(prefix) for prefix in EXCLUDED_ANSWER_PREFIXES):
        return False
    return len(answer.split()) <= 10


def extract_clinical_vignette(question: str) -> str:
    """Remove the trailing multiple-choice diagnosis question stem to keep an open vignette."""
    cleaned = _clean_text(question)
    lowered = cleaned.lower()

    cue_pos = -1
    for cue in DIAGNOSIS_PROMPT_CUES:
        cue_pos = max(cue_pos, lowered.rfind(cue))

    if cue_pos == -1:
        return cleaned

    prefix = cleaned[:cue_pos]
    boundary = max(prefix.rfind(". "), prefix.rfind("? "), prefix.rfind("! "), prefix.rfind("\n"))
    if boundary == -1:
        return cleaned

    cutoff = boundary + 1 if prefix[boundary] in ".?!" else boundary
    vignette = cleaned[:cutoff].strip()
    return vignette if len(vignette) >= 40 else cleaned


def select_diagnostic_cases(
    records: Iterable[Mapping[str, Any]],
    *,
    limit: int,
    seed: int = 42,
    dataset_name: str = DEFAULT_DATASET_NAME,
    split: str = DEFAULT_DATASET_SPLIT,
) -> list[BenchmarkCase]:
    """Filter records to diagnostic vignettes and sample deterministically with `seed`."""
    if limit < 1:
        raise ValueError("limit must be at least 1.")

    candidates: list[BenchmarkCase] = []
    seen_vignettes: set[str] = set()

    for idx, record in enumerate(records):
        if not is_diagnosis_record(record):
            continue

        vignette = extract_clinical_vignette(str(record["question"]))
        ground_truth = _resolve_ground_truth(record)
        dedup_key = vignette.lower()
        if not vignette or not ground_truth or dedup_key in seen_vignettes:
            continue
        seen_vignettes.add(dedup_key)

        candidates.append(
            BenchmarkCase(
                case_id=f"medqa-{idx:05d}",
                vignette=vignette,
                ground_truth=ground_truth,
                source_dataset=dataset_name,
                split=split,
            )
        )

    if not candidates:
        raise ValueError("No valid diagnostic vignettes found in dataset.")

    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:limit]


def load_hf_diagnostic_dataset(
    dataset_name: str = DEFAULT_DATASET_NAME,
    split: str = DEFAULT_DATASET_SPLIT,
) -> Any:
    """Load the held-out parquet-backed Hugging Face MedQA split without remote code."""
    from datasets import load_dataset

    logger.info("Loading Hugging Face dataset '%s' (split='%s')...", dataset_name, split)
    return load_dataset(dataset_name, split=split)


def load_checkpoint_records(
    jsonl_path: Path,
) -> dict[tuple[str, EvaluationMode], BenchmarkRunRecord]:
    """Load and deduplicate completed `(case_id, mode)` records from JSONL checkpoints."""
    completed: dict[tuple[str, EvaluationMode], BenchmarkRunRecord] = {}
    if not jsonl_path.exists():
        return completed

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = BenchmarkRunRecord.model_validate_json(stripped)
            except (ValidationError, ValueError) as exc:
                logger.warning(
                    "Skipping malformed checkpoint line %d in '%s': %s",
                    line_num,
                    jsonl_path,
                    exc,
                )
                continue
            completed[(record.case_id, record.mode)] = record

    return completed


def append_checkpoint_record(jsonl_path: Path, record: BenchmarkRunRecord) -> None:
    """Append one completed benchmark run record to JSONL and flush immediately."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")
        handle.flush()


def write_checkpoint_records(
    jsonl_path: Path,
    records: Iterable[BenchmarkRunRecord],
) -> None:
    """Atomically rewrite checkpoint records to `runs.jsonl`."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = jsonl_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")
        handle.flush()
    tmp_path.replace(jsonl_path)


async def run_baseline_single_llm(
    vignette: str,
    llm_client: LLMClient,
) -> tuple[list[str], TokenUsage, float, int]:
    """Evaluate a single structured LLM call without retrieval or multi-agent debate."""
    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "system",
            "content": (
                "You are an experienced attending internist. Analyze the clinical vignette and "
                "produce a ranked Top-5 differential diagnosis ordered from most likely (#1) to "
                "least likely (#5). Use specific standard medical diagnosis names."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Patient Vignette:\n{vignette}\n\n"
                "Return up to 5 ranked differential diagnoses in `ranked_diagnoses` with your "
                "most likely diagnosis first, a concise `clinical_rationale`, and `citations=[]`."
            ),
        },
    ]

    started_at = time.perf_counter()
    response = await llm_client.generate_structured(messages, RankedDifferential)
    latency_seconds = round(time.perf_counter() - started_at, 3)
    return list(response.parsed.ranked_diagnoses), response.usage, latency_seconds, 0


async def run_baseline_rag(
    vignette: str,
    llm_client: LLMClient,
    retriever: MedicalRetriever | None,
    *,
    rag_top_k: int = 5,
) -> tuple[list[str], TokenUsage, float, int]:
    """Evaluate a single structured LLM call grounded with retrieved medical literature."""
    started_at = time.perf_counter()
    retrieved_chunks = []
    if retriever is not None:
        try:
            retrieved_chunks = await asyncio.to_thread(retriever.retrieve, vignette, rag_top_k)
        except KnowledgeBaseNotFoundError as exc:
            logger.warning("Knowledge base unavailable during baseline_rag retrieval: %s", exc)
            retrieved_chunks = []

    rag_context = format_context_for_prompt(retrieved_chunks)
    literature_block = ""
    if rag_context:
        literature_block = (
            "\nRETRIEVED MEDICAL LITERATURE:\n"
            f"{rag_context}\n\n"
            "CITATION RULES:\n"
            "- Cite `[Source N]` ONLY when a retrieved passage is genuinely relevant to the "
            "patient's differential.\n"
            "- If none of the retrieved passages are relevant to this case, ignore them "
            "completely and return `citations=[]`.\n"
        )

    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "system",
            "content": (
                "You are an experienced attending internist. Analyze the clinical vignette and "
                "produce a ranked Top-5 differential diagnosis ordered from most likely (#1) to "
                "least likely (#5). Ground your reasoning in retrieved literature only when "
                "genuinely relevant."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Patient Vignette:\n{vignette}\n"
                f"{literature_block}\n"
                "Return up to 5 ranked differential diagnoses in `ranked_diagnoses` with your "
                "most likely diagnosis first."
            ),
        },
    ]

    response = await llm_client.generate_structured(messages, RankedDifferential)
    latency_seconds = round(time.perf_counter() - started_at, 3)
    return (
        list(response.parsed.ranked_diagnoses),
        response.usage,
        latency_seconds,
        len(retrieved_chunks),
    )


async def run_mdt_debate(
    vignette: str,
    engine: MDTDebateEngine,
    *,
    rounds: int = 1,
) -> tuple[list[str], TokenUsage, float, int]:
    """Evaluate the full MDTDebateEngine end-to-end through ConsensusReport."""
    started_at = time.perf_counter()
    snapshot = await engine.run_to_consensus(vignette, rounds=rounds)
    latency_seconds = round(time.perf_counter() - started_at, 3)

    if snapshot.consensus_report is None:
        raise RuntimeError("MDTDebateEngine completed without producing a ConsensusReport.")

    diagnoses = [item.diagnosis for item in snapshot.consensus_report.prioritized_differential]
    return diagnoses, snapshot.token_usage, latency_seconds, len(snapshot.retrieved_chunks)


async def judge_differential(
    ground_truth: str,
    predicted_differential: Sequence[str],
    llm_client: LLMClient,
) -> tuple[DiagnosisJudgeResult, TokenUsage]:
    """Score Top-1 and Top-3 diagnostic recall with a structured clinical LLM-as-judge."""
    top3 = [dx.strip() for dx in predicted_differential[:3] if dx.strip()]
    if not top3:
        return (
            DiagnosisJudgeResult(
                top1_match=False,
                top3_match=False,
                matched_diagnosis="",
                rationale="No candidate diagnoses were returned by the evaluated mode.",
            ),
            TokenUsage(),
        )

    ranked_lines = "\n".join(f"  [{idx}] {dx}" for idx, dx in enumerate(top3, start=1))
    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "system",
            "content": JUDGE_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": (
                f"Ground-Truth Diagnosis:\n{ground_truth}\n\n"
                f"Predicted Top-3 Differential (ranked):\n{ranked_lines}\n\n"
                "Return the structured match verdict and concise rationale."
            ),
        },
    ]

    response = await llm_client.generate_structured(
        messages,
        DiagnosisJudgeResult,
        temperature=0.0,
    )
    return response.parsed, response.usage


async def evaluate_benchmark(
    cases: Sequence[BenchmarkCase],
    *,
    modes: Sequence[EvaluationMode],
    output_dir: Path,
    llm_client: LLMClient,
    retriever: MedicalRetriever | None,
    engine: MDTDebateEngine | None = None,
    rounds: int = 1,
    rag_top_k: int = 5,
) -> list[BenchmarkRunRecord]:
    """Run all requested `(case, mode)` pairs with incremental JSONL checkpointing."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "runs.jsonl"
    completed = load_checkpoint_records(jsonl_path)

    active_engine = engine
    if active_engine is None and "mdt_debate" in modes:
        active_engine = MDTDebateEngine(
            llm_client=llm_client,
            retriever=retriever,
            rag_top_k=rag_top_k,
        )

    model_name = getattr(llm_client, "model", "")
    total_pairs = len(cases) * len(modes)
    logger.info(
        "Starting benchmark: %d case(s) x %d mode(s) = %d pair(s); %d checkpoint(s) loaded from '%s'.",
        len(cases),
        len(modes),
        total_pairs,
        len(completed),
        jsonl_path,
    )

    pair_index = 0
    for case in cases:
        for mode in modes:
            pair_index += 1
            key = (case.case_id, mode)
            if key in completed:
                logger.info(
                    "[%d/%d] Skipping cached pair case_id=%s mode=%s",
                    pair_index,
                    total_pairs,
                    case.case_id,
                    mode,
                )
                continue

            logger.info(
                "[%d/%d] Running case_id=%s mode=%s (ground_truth=%r)",
                pair_index,
                total_pairs,
                case.case_id,
                mode,
                case.ground_truth,
            )
            if mode == "baseline_single_llm":
                predicted, usage, latency_s, chunk_count = await run_baseline_single_llm(
                    case.vignette,
                    llm_client,
                )
            elif mode == "baseline_rag":
                predicted, usage, latency_s, chunk_count = await run_baseline_rag(
                    case.vignette,
                    llm_client,
                    retriever,
                    rag_top_k=rag_top_k,
                )
            elif mode == "mdt_debate":
                assert active_engine is not None
                predicted, usage, latency_s, chunk_count = await run_mdt_debate(
                    case.vignette,
                    active_engine,
                    rounds=rounds,
                )
            else:
                raise ValueError(f"Unsupported evaluation mode: {mode!r}")

            verdict, judge_usage = await judge_differential(
                case.ground_truth,
                predicted,
                llm_client,
            )

            record = BenchmarkRunRecord(
                case_id=case.case_id,
                mode=mode,
                ground_truth=case.ground_truth,
                predicted_differential=predicted,
                top1_match=verdict.top1_match,
                top3_match=verdict.top3_match,
                matched_diagnosis=verdict.matched_diagnosis,
                judge_rationale=verdict.rationale,
                latency_seconds=latency_s,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                judge_tokens=judge_usage.total_tokens,
                retrieved_chunks_count=chunk_count,
                model=model_name,
                timestamp_utc=datetime.now(UTC).isoformat(),
            )
            append_checkpoint_record(jsonl_path, record)
            completed[key] = record

            logger.info(
                "[%d/%d] Completed case_id=%s mode=%s top1=%s top3=%s latency=%.2fs "
                "inference_tokens=%d judge_tokens=%d",
                pair_index,
                total_pairs,
                case.case_id,
                mode,
                record.top1_match,
                record.top3_match,
                record.latency_seconds,
                record.total_tokens,
                record.judge_tokens,
            )

    active_records: list[BenchmarkRunRecord] = []
    for case in cases:
        for mode in modes:
            record = completed.get((case.case_id, mode))
            if record is not None:
                active_records.append(record)
    return active_records


async def rejudge_benchmark(
    cases: Sequence[BenchmarkCase],
    *,
    modes: Sequence[EvaluationMode],
    output_dir: Path,
    llm_client: LLMClient,
    max_concurrency: int = 3,
) -> list[BenchmarkRunRecord]:
    """Re-score existing checkpointed records without re-running inference calls."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "runs.jsonl"
    completed = load_checkpoint_records(jsonl_path)
    if not completed:
        raise FileNotFoundError(
            f"No existing checkpoint records found at '{jsonl_path}' to re-judge."
        )

    target_keys = [
        (case.case_id, mode)
        for case in cases
        for mode in modes
        if (case.case_id, mode) in completed
    ]
    missing_count = (len(cases) * len(modes)) - len(target_keys)
    logger.info(
        "Re-judging %d existing checkpoint record(s) from '%s' (%d pair(s) not yet cached).",
        len(target_keys),
        jsonl_path,
        missing_count,
    )

    semaphore = asyncio.Semaphore(max(1, max_concurrency))

    async def _score_one(
        idx: int,
        key: tuple[str, EvaluationMode],
    ) -> tuple[tuple[str, EvaluationMode], BenchmarkRunRecord]:
        existing = completed[key]
        async with semaphore:
            verdict, judge_usage = await judge_differential(
                existing.ground_truth,
                existing.predicted_differential,
                llm_client,
            )
        updated = existing.model_copy(
            update={
                "top1_match": verdict.top1_match,
                "top3_match": verdict.top3_match,
                "matched_diagnosis": verdict.matched_diagnosis,
                "judge_rationale": verdict.rationale,
                "judge_tokens": judge_usage.total_tokens,
                "timestamp_utc": datetime.now(UTC).isoformat(),
            }
        )
        logger.info(
            "[%d/%d] Re-judged case_id=%s mode=%s top1=%s->%s top3=%s->%s judge_tokens=%d",
            idx,
            len(target_keys),
            updated.case_id,
            updated.mode,
            existing.top1_match,
            updated.top1_match,
            existing.top3_match,
            updated.top3_match,
            updated.judge_tokens,
        )
        return key, updated

    scored_pairs = await asyncio.gather(
        *(_score_one(idx, key) for idx, key in enumerate(target_keys, start=1))
    )
    for key, updated in scored_pairs:
        completed[key] = updated

    write_checkpoint_records(jsonl_path, completed.values())

    active_records: list[BenchmarkRunRecord] = []
    for case in cases:
        for mode in modes:
            record = completed.get((case.case_id, mode))
            if record is not None:
                active_records.append(record)
    return active_records


def aggregate_mode_summaries(
    records: Sequence[BenchmarkRunRecord],
    modes: Sequence[EvaluationMode] = ALL_MODES,
) -> list[ModeSummary]:
    """Compute per-mode Top-1/Top-3 recall, mean latency, and mean inference tokens."""
    summaries: list[ModeSummary] = []
    for mode in modes:
        mode_records = [rec for rec in records if rec.mode == mode]
        count = len(mode_records)
        if count == 0:
            summaries.append(
                ModeSummary(
                    mode=mode,
                    cases_evaluated=0,
                    top1_hits=0,
                    top3_hits=0,
                    top1_recall=0.0,
                    top3_recall=0.0,
                    mean_latency_seconds=0.0,
                    mean_inference_tokens=0.0,
                    mean_judge_tokens=0.0,
                )
            )
            continue

        top1_hits = sum(1 for rec in mode_records if rec.top1_match)
        top3_hits = sum(1 for rec in mode_records if rec.top3_match)
        mean_latency = round(sum(rec.latency_seconds for rec in mode_records) / count, 2)
        mean_inference_tokens = round(sum(rec.total_tokens for rec in mode_records) / count, 1)
        mean_judge_tokens = round(sum(rec.judge_tokens for rec in mode_records) / count, 1)

        summaries.append(
            ModeSummary(
                mode=mode,
                cases_evaluated=count,
                top1_hits=top1_hits,
                top3_hits=top3_hits,
                top1_recall=round(top1_hits / count, 4),
                top3_recall=round(top3_hits / count, 4),
                mean_latency_seconds=mean_latency,
                mean_inference_tokens=mean_inference_tokens,
                mean_judge_tokens=mean_judge_tokens,
            )
        )
    return summaries


def generate_summary_markdown(
    summaries: Sequence[ModeSummary],
    records: Sequence[BenchmarkRunRecord],
    cases: Sequence[BenchmarkCase],
    *,
    dataset_name: str = DEFAULT_DATASET_NAME,
    split: str = DEFAULT_DATASET_SPLIT,
    seed: int = 42,
    rounds: int = 1,
    rag_top_k: int = 5,
) -> str:
    """Render a clean Markdown benchmark report with comparison table and methodology notes."""
    modes = [summary.mode for summary in summaries]
    models_used = sorted({rec.model for rec in records if rec.model})
    model_str = ", ".join(models_used) if models_used else "Unknown"

    lines: list[str] = [
        "# MDT Debate Engine — Evaluation Benchmark Summary",
        "",
        "## Comparison Table",
        "",
        "| Mode | Cases | Top-1 Recall | Top-3 Recall | Mean Latency (s) | Mean Inference Tokens* |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for summary in summaries:
        label = MODE_LABELS.get(summary.mode, summary.mode)
        top1_pct = f"{summary.top1_recall * 100:.1f}% ({summary.top1_hits}/{summary.cases_evaluated})"
        top3_pct = f"{summary.top3_recall * 100:.1f}% ({summary.top3_hits}/{summary.cases_evaluated})"
        lines.append(
            f"| **{label}** (`{summary.mode}`) | {summary.cases_evaluated} | {top1_pct} | "
            f"{top3_pct} | {summary.mean_latency_seconds:.2f} | "
            f"{summary.mean_inference_tokens:,.0f} |"
        )

    lines.extend(
        [
            "",
            (
                "> \\* **Mean Inference Tokens** measures only the evaluated mode's own LLM calls "
                "and strictly excludes LLM-as-judge scoring tokens (tracked separately as "
                "`judge_tokens` in `runs.jsonl`)."
            ),
            "",
            "## Per-Case Breakdown",
            "",
        ]
    )

    header_cols = ["Case ID", "Ground-Truth Diagnosis"] + [
        MODE_LABELS.get(mode, mode) for mode in modes
    ]
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("| " + " | ".join(":---" for _ in header_cols) + " |")

    by_pair = {(rec.case_id, rec.mode): rec for rec in records}
    for case in cases:
        row = [f"`{case.case_id}`", case.ground_truth]
        for mode in modes:
            rec = by_pair.get((case.case_id, mode))
            if rec is None:
                row.append("—")
                continue
            top1_pred = rec.predicted_differential[0] if rec.predicted_differential else "None"
            if rec.top1_match:
                status = "Top-1"
            elif rec.top3_match:
                status = "Top-3"
            else:
                status = "Miss"
            row.append(f"{status} (`#1`: {top1_pred})")
        lines.append("| " + " | ".join(row) + " |")

    sample_caveat = (
        f"This run evaluated **{len(cases)}** held-out vignettes (smoke/small sample); "
        "confidence intervals are wide and results should be interpreted directionally until "
        "scaled to a larger `--limit`."
        if len(cases) < 15
        else f"This run evaluated **{len(cases)}** held-out diagnostic vignettes."
    )

    lines.extend(
        [
            "",
            "## Methodology & Honest Notes",
            "",
            (
                f"- **Dataset & Split**: `{dataset_name}` (`split=\"{split}\"`, parquet-backed, "
                "no `trust_remote_code`), filtered to clinical diagnosis vignettes and sampled "
                f"deterministically with `--seed {seed}`."
            ),
            (
                "- **Open-Ended Protocol**: Multiple-choice answer options and trailing choice "
                "stems are withheld so all modes perform open-ended differential diagnosis rather "
                "than 4-option elimination."
            ),
            (
                f"- **Evaluated Configurations**: Model `{model_str}`; `baseline_rag` and "
                f"`mdt_debate` retrieve up to `top_k={rag_top_k}` deduplicated chunks from the "
                f"local ChromaDB MedQuAD knowledge base; `mdt_debate` runs `rounds={rounds}` "
                "followed by `ConsensusReport` synthesis."
            ),
            (
                "- **Scoring**: Top-1 and Top-3 Diagnostic Recall are graded by a structured "
                "Pydantic LLM-as-judge (`temperature=0.0`) using an asymmetric specificity rule: "
                "standard clinical synonyms, abbreviations, and clinically valid specific "
                "subtypes/etiologies of a broad ground-truth label count as matches, whereas "
                "overly broad predictions against a specific ground truth are rejected."
            ),
            (
                f"- **Sample Size & Limitations**: {sample_caveat} Multi-agent debate trades "
                "higher latency and token consumption for broader differential exploration and "
                "CRIT-audited reasoning; single-LLM baselines can still match or exceed Top-1 "
                "recall on textbook single-diagnosis vignettes."
            ),
            "",
        ]
    )

    return "\n".join(lines)


def generate_benchmark_chart(
    summaries: Sequence[ModeSummary],
    output_path: Path,
) -> Path:
    """Render a side-by-side chart of Top-1/Top-3 recall, latency, and inference tokens."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [MODE_LABELS.get(item.mode, item.mode) for item in summaries]
    x_positions = list(range(len(summaries)))
    top1_pcts = [item.top1_recall * 100.0 for item in summaries]
    top3_pcts = [item.top3_recall * 100.0 for item in summaries]
    latencies = [item.mean_latency_seconds for item in summaries]
    tokens = [item.mean_inference_tokens for item in summaries]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel 1: Diagnostic Recall (Top-1 vs Top-3)
    ax_recall = axes[0]
    bar_width = 0.36
    bars_top1 = ax_recall.bar(
        [x - bar_width / 2 for x in x_positions],
        top1_pcts,
        width=bar_width,
        label="Top-1 Recall",
        color="#2563eb",
    )
    bars_top3 = ax_recall.bar(
        [x + bar_width / 2 for x in x_positions],
        top3_pcts,
        width=bar_width,
        label="Top-3 Recall",
        color="#0ea5e9",
    )
    ax_recall.set_title("Diagnostic Recall (%)", fontsize=11, fontweight="bold")
    ax_recall.set_ylabel("Recall (%)")
    ax_recall.set_ylim(0, 112)
    ax_recall.set_xticks(x_positions, labels, rotation=12, ha="right")
    ax_recall.grid(axis="y", linestyle="--", alpha=0.35)
    ax_recall.legend(frameon=False, loc="upper left", fontsize=9)
    for bar in list(bars_top1) + list(bars_top3):
        height = bar.get_height()
        ax_recall.text(
            bar.get_x() + bar.get_width() / 2,
            height + 2.0,
            f"{height:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    # Panel 2: Mean End-to-End Latency (s)
    ax_latency = axes[1]
    latency_colors = ["#64748b", "#0f766e", "#d97706"][: len(summaries)]
    bars_lat = ax_latency.bar(x_positions, latencies, width=0.52, color=latency_colors)
    ax_latency.set_title("Mean Latency (s)", fontsize=11, fontweight="bold")
    ax_latency.set_ylabel("Seconds / Case")
    max_lat = max(latencies) if latencies else 1.0
    ax_latency.set_ylim(0, max(1.0, max_lat * 1.22))
    ax_latency.set_xticks(x_positions, labels, rotation=12, ha="right")
    ax_latency.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in bars_lat:
        height = bar.get_height()
        ax_latency.text(
            bar.get_x() + bar.get_width() / 2,
            height + max(0.05, max_lat * 0.025),
            f"{height:.1f}s",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    # Panel 3: Mean Inference Tokens per Case (excluding judge tokens)
    ax_tokens = axes[2]
    token_colors = ["#64748b", "#0f766e", "#d97706"][: len(summaries)]
    bars_tok = ax_tokens.bar(x_positions, tokens, width=0.52, color=token_colors)
    ax_tokens.set_title("Mean Inference Tokens / Case", fontsize=11, fontweight="bold")
    ax_tokens.set_ylabel("Inference Tokens (excl. Judge)")
    max_tok = max(tokens) if tokens else 100.0
    ax_tokens.set_ylim(0, max(100.0, max_tok * 1.22))
    ax_tokens.set_xticks(x_positions, labels, rotation=12, ha="right")
    ax_tokens.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in bars_tok:
        height = bar.get_height()
        ax_tokens.text(
            bar.get_x() + bar.get_width() / 2,
            height + max(5.0, max_tok * 0.025),
            f"{height:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    n_cases = max((item.cases_evaluated for item in summaries), default=0)
    fig.suptitle(
        f"MDT Debate Engine Evaluation Benchmark (MedQA-USMLE Test Split, n={n_cases})",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the checkpointed evaluation benchmark."""
    parser = argparse.ArgumentParser(
        description="Run the checkpointed 3-mode MDT clinical evaluation benchmark.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=15,
        help="Number of held-out diagnostic vignettes to evaluate (default: 15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic vignette sampling (default: 42).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(ALL_MODES),
        default=list(ALL_MODES),
        help="Evaluation modes to run (default: baseline_single_llm baseline_rag mdt_debate).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for runs.jsonl, summary.md, and chart PNG (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_NAME,
        help=f"Hugging Face parquet dataset ID (default: {DEFAULT_DATASET_NAME}).",
    )
    parser.add_argument(
        "--rag-top-k",
        type=int,
        default=5,
        help="Number of deduplicated RAG chunks retrieved for RAG/MDT modes (default: 5).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="Number of debate rounds for mdt_debate mode (default: 1).",
    )
    parser.add_argument(
        "--rejudge",
        action="store_true",
        default=False,
        help=(
            "Re-score existing records in runs.jsonl with the updated judge without "
            "re-running inference calls, then regenerate summary.md and benchmark_chart.png."
        ),
    )
    return parser.parse_args(argv)


async def _run_cli_async(args: argparse.Namespace) -> int:
    """Execute the benchmark pipeline asynchronously and write summary artifacts."""
    settings = get_settings()
    raw_dataset = load_hf_diagnostic_dataset(args.dataset, split=DEFAULT_DATASET_SPLIT)
    cases = select_diagnostic_cases(
        raw_dataset,
        limit=args.limit,
        seed=args.seed,
        dataset_name=args.dataset,
        split=DEFAULT_DATASET_SPLIT,
    )

    retriever: MedicalRetriever | None = None
    if not args.rejudge and ("baseline_rag" in args.modes or "mdt_debate" in args.modes):
        retriever = MedicalRetriever()

    async with LLMClient(settings=settings) as llm_client:
        if args.rejudge:
            records = await rejudge_benchmark(
                cases,
                modes=args.modes,
                output_dir=args.output_dir,
                llm_client=llm_client,
            )
        else:
            records = await evaluate_benchmark(
                cases,
                modes=args.modes,
                output_dir=args.output_dir,
                llm_client=llm_client,
                retriever=retriever,
                rounds=args.rounds,
                rag_top_k=args.rag_top_k,
            )

    summaries = aggregate_mode_summaries(records, modes=args.modes)
    summary_md = generate_summary_markdown(
        summaries,
        records,
        cases,
        dataset_name=args.dataset,
        split=DEFAULT_DATASET_SPLIT,
        seed=args.seed,
        rounds=args.rounds,
        rag_top_k=args.rag_top_k,
    )

    summary_path = args.output_dir / "summary.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary_md, encoding="utf-8")

    chart_path = generate_benchmark_chart(summaries, args.output_dir / "benchmark_chart.png")
    logger.info("Wrote benchmark summary to '%s' and chart to '%s'.", summary_path, chart_path)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the checkpointed evaluation benchmark."""
    configure_logging()
    args = parse_args(argv)
    return asyncio.run(_run_cli_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
