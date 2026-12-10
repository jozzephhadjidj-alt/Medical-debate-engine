"""Offline unit tests for the checkpointed clinical evaluation benchmark."""

from __future__ import annotations

import ast
import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from mdt_engine.graph import SessionSnapshot
from mdt_engine.llm_client import StructuredResponse, TokenUsage
from mdt_engine.schemas import ConsensusReport, PrioritizedDiagnosis, RetrievedChunk

T = TypeVar("T", bound=BaseModel)


def _load_benchmark_module() -> Any:
    """Import eval/benchmark.py without mutating global sys.path."""
    script_path = Path(__file__).resolve().parents[1] / "eval" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("mdt_eval_benchmark", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SAMPLE_MEDQA_RECORDS = [
    {
        "question": (
            "A 62-year-old man presents with crushing substernal chest pain radiating to his "
            "left jaw, diaphoresis, and ST-segment elevations in leads II, III, and aVF. "
            "Which of the following is the most likely diagnosis?"
        ),
        "answer": "Acute myocardial infarction",
        "answer_idx": "A",
        "options": {
            "A": "Acute myocardial infarction",
            "B": "Gastroesophageal reflux disease",
            "C": "Costochondritis",
            "D": "Panic attack",
        },
    },
    {
        "question": (
            "A 24-year-old woman presents with oligomenorrhea, acne, hirsutism, and obesity. "
            "Pelvic ultrasound shows enlarged ovaries with multiple peripheral follicles. "
            "What is the most likely diagnosis of this patient?"
        ),
        "answer": "Polycystic ovarian syndrome (PCOS)",
        "answer_idx": "B",
        "options": {
            "A": "Cushing syndrome",
            "B": "Polycystic ovarian syndrome (PCOS)",
            "C": "Prolactinoma",
            "D": "Hypothyroidism",
        },
    },
    {
        "question": (
            "A 55-year-old man with atrial fibrillation takes warfarin. Which of the following "
            "is the mechanism of action of this medication?"
        ),
        "answer": "Inhibition of vitamin K epoxide reductase",
        "answer_idx": "C",
        "options": {
            "A": "Direct thrombin inhibition",
            "B": "Factor Xa inhibition",
            "C": "Inhibition of vitamin K epoxide reductase",
            "D": "Platelet COX-1 inhibition",
        },
    },
    {
        "question": (
            "A 70-year-old woman with fever and cough has right lower lobe consolidation. "
            "Which of the following is the most appropriate next step in management?"
        ),
        "answer": "Start empiric antibiotic therapy",
        "answer_idx": "A",
        "options": {
            "A": "Start empiric antibiotic therapy",
            "B": "Order bronchoscopy",
            "C": "Reassure the patient",
            "D": "Perform thoracentesis",
        },
    },
    {
        "question": (
            "A 5-year-old child presents with bloody diarrhea, thrombocytopenia, hemolytic "
            "anemia with schistocytes, and elevated creatinine. "
            'Which of the following is the most likely diagnosis?"'
        ),
        "answer": "Hemolytic uremic syndrome",
        "answer_idx": "D",
        "options": {
            "A": "Henoch-Schonlein purpura",
            "B": "Immune thrombocytopenic purpura",
            "C": "Acute lymphoblastic leukemia",
            "D": "Hemolytic uremic syndrome",
        },
    },
]


class _FakeRetriever:
    def __init__(self) -> None:
        self.queries: list[tuple[str, int]] = []

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        self.queries.append((query, top_k))
        return [
            RetrievedChunk(
                source_id="medquad-001#chunk-0",
                title="Acute Coronary Syndrome Overview",
                source="MedQuAD (symptoms)",
                content="ST-elevation myocardial infarction presents with crushing chest pain.",
                score=0.91,
            )
        ]


class _FakeLLMClient:
    """Offline mock LLM client for baseline differentials and structured judging."""

    def __init__(self, bench_mod: Any) -> None:
        self.model = "gemini-2.5-flash"
        self._bench = bench_mod
        self.differential_calls: list[dict[str, Any]] = []
        self.judge_calls: list[dict[str, Any]] = []

    async def generate_structured(
        self,
        messages: Sequence[dict[str, Any]],
        response_model: type[T],
        *,
        temperature: float | None = None,
    ) -> StructuredResponse[T]:
        user_text = str(messages[-1]["content"])

        if response_model is self._bench.RankedDifferential:
            self.differential_calls.append({"user": user_text, "temperature": temperature})
            if "ST-segment elevations" in user_text:
                if "RETRIEVED MEDICAL LITERATURE" in user_text:
                    dx_list = ["MI", "Unstable angina", "Aortic dissection"]
                    citations = ["[Source 1] Acute Coronary Syndrome Overview"]
                    tokens = 420
                else:
                    dx_list = ["Pericarditis", "Acute myocardial infarction", "Aortic dissection"]
                    citations = []
                    tokens = 250
            else:
                dx_list = ["Polycystic ovarian syndrome", "Cushing syndrome", "Hypothyroidism"]
                citations = []
                tokens = 260

            parsed = self._bench.RankedDifferential(
                ranked_diagnoses=dx_list,
                clinical_rationale="Structured clinical reasoning.",
                citations=citations,
            )
            usage = TokenUsage(
                prompt_tokens=tokens - 60,
                completion_tokens=60,
                total_tokens=tokens,
                latency_ms=12.0,
            )
            return StructuredResponse(
                parsed=parsed,  # type: ignore[arg-type]
                usage=usage,
                model=self.model,
                provider="gemini",
            )

        if response_model is self._bench.DiagnosisJudgeResult:
            system_text = str(messages[0]["content"])
            self.judge_calls.append(
                {"system": system_text, "user": user_text, "temperature": temperature}
            )
            lines = [line.strip() for line in user_text.splitlines() if line.strip()]
            gt_idx = lines.index("Ground-Truth Diagnosis:") + 1
            ground_truth = lines[gt_idx].lower()
            candidates = [
                line.split("]", 1)[1].strip()
                for line in lines
                if line.startswith("[") and "]" in line
            ]

            def _matches(candidate: str) -> bool:
                c = candidate.lower()
                if ground_truth in c or c in ground_truth:
                    return True
                if "myocardial infarction" in ground_truth and c in {"mi", "stemi"}:
                    return True
                if "toxic exposure" in ground_truth and "carbon monoxide poisoning" in c:
                    return True
                return "polycystic ovarian syndrome" in ground_truth and "pcos" in c

            top1 = bool(candidates) and _matches(candidates[0])
            matched = next((cand for cand in candidates[:3] if _matches(cand)), "")
            top3 = bool(matched)
            parsed_verdict = self._bench.DiagnosisJudgeResult(
                top1_match=top1,
                top3_match=top3,
                matched_diagnosis=matched,
                rationale="Matched via clinical synonym comparison." if top3 else "No match found.",
            )
            judge_usage = TokenUsage(
                prompt_tokens=80,
                completion_tokens=25,
                total_tokens=105,
                latency_ms=8.0,
            )
            return StructuredResponse(
                parsed=parsed_verdict,  # type: ignore[arg-type]
                usage=judge_usage,
                model=self.model,
                provider="gemini",
            )

        raise AssertionError(f"Unexpected response_model: {response_model}")


class _FakeMDTEngine:
    """Offline mock MDTDebateEngine returning a valid ConsensusReport snapshot."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    async def run_to_consensus(self, symptoms: str, rounds: int = 1) -> SessionSnapshot:
        self.calls.append((symptoms, rounds))
        if "ST-segment elevations" in symptoms:
            top_dx = "Acute myocardial infarction"
            second_dx = "Aortic dissection"
        else:
            top_dx = "Polycystic ovarian syndrome (PCOS)"
            second_dx = "Hyperprolactinemia"

        report = ConsensusReport(
            executive_summary="Calibrated MDT consensus prioritizing the lead diagnosis.",
            prioritized_differential=[
                PrioritizedDiagnosis(
                    diagnosis=top_dx,
                    likelihood="High",
                    clinical_rationale="Strong presentation match.",
                    recommended_next_step="First-line confirmatory workup.",
                ),
                PrioritizedDiagnosis(
                    diagnosis=second_dx,
                    likelihood="Must-exclude",
                    clinical_rationale="Safety-net rule-out.",
                    recommended_next_step="Targeted screening if red flags emerge.",
                ),
            ],
            recommended_immediate_action="Perform focused first-line diagnostic evaluation.",
            unresolved_disagreements=[],
        )
        return SessionSnapshot(
            thread_id="bench-mdt-thread",
            symptoms=symptoms,
            current_round=rounds,
            is_complete=True,
            consensus_report=report,
            retrieved_chunks=[
                RetrievedChunk(
                    source_id="medquad-001#chunk-0",
                    title="Acute Coronary Syndrome Overview",
                    source="MedQuAD (symptoms)",
                    content="ST-elevation myocardial infarction presents with crushing chest pain.",
                    score=0.91,
                )
            ],
            token_usage=TokenUsage(
                prompt_tokens=1500,
                completion_tokens=450,
                total_tokens=1950,
                latency_ms=42.0,
            ),
        )


class TestVignetteFilteringAndSampling:
    def test_filters_only_diagnosis_vignettes_and_strips_choice_stem(self) -> None:
        bench = _load_benchmark_module()

        assert bench.is_diagnosis_record(SAMPLE_MEDQA_RECORDS[0]) is True
        assert bench.is_diagnosis_record(SAMPLE_MEDQA_RECORDS[1]) is True
        assert bench.is_diagnosis_record(SAMPLE_MEDQA_RECORDS[2]) is False
        assert bench.is_diagnosis_record(SAMPLE_MEDQA_RECORDS[3]) is False
        assert bench.is_diagnosis_record(SAMPLE_MEDQA_RECORDS[4]) is True

        cases_seed_42 = bench.select_diagnostic_cases(SAMPLE_MEDQA_RECORDS, limit=3, seed=42)
        cases_seed_42_repeat = bench.select_diagnostic_cases(
            SAMPLE_MEDQA_RECORDS, limit=3, seed=42
        )
        assert [c.case_id for c in cases_seed_42] == [c.case_id for c in cases_seed_42_repeat]
        assert len(cases_seed_42) == 3
        assert {c.ground_truth for c in cases_seed_42} == {
            "Acute myocardial infarction",
            "Polycystic ovarian syndrome (PCOS)",
            "Hemolytic uremic syndrome",
        }
        for case in cases_seed_42:
            assert case.split == "test"
            assert "which of the following" not in case.vignette.lower()
            assert "most likely diagnosis" not in case.vignette.lower()
            assert not case.vignette.endswith('"')

    def test_diagnosis_judge_validator_enforces_top1_implies_top3(self) -> None:
        bench = _load_benchmark_module()
        verdict = bench.DiagnosisJudgeResult(
            top1_match=True,
            top3_match=False,
            matched_diagnosis="MI",
            rationale="Direct synonym match at rank 1.",
        )
        assert verdict.top1_match is True
        assert verdict.top3_match is True

    async def test_judge_prompt_enforces_asymmetric_specificity_rule(self) -> None:
        bench = _load_benchmark_module()
        llm = _FakeLLMClient(bench)

        verdict, _ = await bench.judge_differential(
            "Toxic exposure",
            ["Carbon monoxide poisoning", "Polycythemia vera"],
            llm,  # type: ignore[arg-type]
        )

        assert verdict.top1_match is True
        assert verdict.top3_match is True
        assert len(llm.judge_calls) == 1
        system_prompt = llm.judge_calls[0]["system"]
        assert system_prompt == bench.JUDGE_SYSTEM_PROMPT
        assert "Toxic exposure" in system_prompt
        assert "Carbon monoxide poisoning" in system_prompt
        assert "MUST count as a match" in system_prompt
        assert "Do NOT count an overly broad prediction" in system_prompt
        assert "Infection" in system_prompt
        assert "Biliary atresia" in system_prompt


class TestCheckpointingAggregationAndOutputs:
    async def test_jsonl_resume_deduplication_aggregation_and_artifacts(
        self,
        tmp_path: Path,
    ) -> None:
        bench = _load_benchmark_module()
        cases = [
            bench.BenchmarkCase(
                case_id="medqa-00000",
                vignette=(
                    "A 62-year-old man presents with crushing substernal chest pain radiating to "
                    "his left jaw, diaphoresis, and ST-segment elevations in leads II, III, aVF."
                ),
                ground_truth="Acute myocardial infarction",
            ),
            bench.BenchmarkCase(
                case_id="medqa-00001",
                vignette=(
                    "A 24-year-old woman presents with oligomenorrhea, acne, hirsutism, and "
                    "enlarged ovaries with multiple peripheral follicles."
                ),
                ground_truth="Polycystic ovarian syndrome (PCOS)",
            ),
        ]

        # Pre-seed runs.jsonl with a stale entry and a newer duplicate for (medqa-00000, baseline_single_llm)
        output_dir = tmp_path / "results"
        jsonl_path = output_dir / "runs.jsonl"
        stale_rec = bench.BenchmarkRunRecord(
            case_id="medqa-00000",
            mode="baseline_single_llm",
            ground_truth="Acute myocardial infarction",
            predicted_differential=["Gastritis"],
            top1_match=False,
            top3_match=False,
            matched_diagnosis="",
            judge_rationale="Stale run.",
            latency_seconds=9.9,
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            judge_tokens=99,
            retrieved_chunks_count=0,
            model="gemini-2.5-flash",
            timestamp_utc="2026-12-10T00:00:00+00:00",
        )
        cached_rec = bench.BenchmarkRunRecord(
            case_id="medqa-00000",
            mode="baseline_single_llm",
            ground_truth="Acute myocardial infarction",
            predicted_differential=["Pericarditis", "Acute myocardial infarction"],
            top1_match=False,
            top3_match=True,
            matched_diagnosis="Acute myocardial infarction",
            judge_rationale="Matched at rank 2.",
            latency_seconds=1.5,
            prompt_tokens=190,
            completion_tokens=60,
            total_tokens=250,
            judge_tokens=105,
            retrieved_chunks_count=0,
            model="gemini-2.5-flash",
            timestamp_utc="2026-12-10T00:05:00+00:00",
        )
        bench.append_checkpoint_record(jsonl_path, stale_rec)
        bench.append_checkpoint_record(jsonl_path, cached_rec)

        loaded_map = bench.load_checkpoint_records(jsonl_path)
        assert len(loaded_map) == 1
        assert loaded_map[("medqa-00000", "baseline_single_llm")].top3_match is True
        assert loaded_map[("medqa-00000", "baseline_single_llm")].total_tokens == 250

        llm = _FakeLLMClient(bench)
        retriever = _FakeRetriever()
        engine = _FakeMDTEngine()

        records = await bench.evaluate_benchmark(
            cases,
            modes=bench.ALL_MODES,
            output_dir=output_dir,
            llm_client=llm,  # type: ignore[arg-type]
            retriever=retriever,  # type: ignore[arg-type]
            engine=engine,  # type: ignore[arg-type]
            rounds=1,
            rag_top_k=5,
        )

        # 6 total pairs (2 cases x 3 modes); 1 was cached so only 5 executed
        assert len(records) == 6
        assert len(llm.differential_calls) == 3  # 1 single_llm + 2 rag
        assert len(engine.calls) == 2
        assert len(llm.judge_calls) == 5
        assert len(retriever.queries) == 2

        # Re-running immediately skips all 6 cached pairs with zero new LLM/engine calls
        records_rerun = await bench.evaluate_benchmark(
            cases,
            modes=bench.ALL_MODES,
            output_dir=output_dir,
            llm_client=llm,  # type: ignore[arg-type]
            retriever=retriever,  # type: ignore[arg-type]
            engine=engine,  # type: ignore[arg-type]
            rounds=1,
            rag_top_k=5,
        )
        assert len(records_rerun) == 6
        assert len(llm.differential_calls) == 3
        assert len(engine.calls) == 2
        assert len(llm.judge_calls) == 5

        # Verify aggregation metrics and strict separation of inference vs judge tokens
        summaries = bench.aggregate_mode_summaries(records, modes=bench.ALL_MODES)
        by_mode = {s.mode: s for s in summaries}

        assert by_mode["baseline_single_llm"].top1_recall == pytest.approx(0.5)
        assert by_mode["baseline_single_llm"].top3_recall == pytest.approx(1.0)
        assert by_mode["baseline_single_llm"].mean_inference_tokens == pytest.approx(255.0)
        assert by_mode["baseline_single_llm"].mean_judge_tokens == pytest.approx(105.0)

        # Synonym match "MI" -> "Acute myocardial infarction" counted as Top-1 for baseline_rag
        assert by_mode["baseline_rag"].top1_recall == pytest.approx(1.0)
        assert by_mode["baseline_rag"].top3_recall == pytest.approx(1.0)
        assert by_mode["baseline_rag"].mean_inference_tokens == pytest.approx(340.0)

        assert by_mode["mdt_debate"].top1_recall == pytest.approx(1.0)
        assert by_mode["mdt_debate"].top3_recall == pytest.approx(1.0)
        assert by_mode["mdt_debate"].mean_inference_tokens == pytest.approx(1950.0)

        # Summary markdown contains table, split='test', and inference-token exclusion note
        summary_md = bench.generate_summary_markdown(
            summaries,
            records,
            cases,
            seed=42,
            rounds=1,
            rag_top_k=5,
        )
        assert "## Comparison Table" in summary_md
        assert "Mean Inference Tokens*" in summary_md
        assert "strictly excludes LLM-as-judge scoring tokens" in summary_md
        assert 'split="test"' in summary_md
        assert "`baseline_single_llm`" in summary_md
        assert "`baseline_rag`" in summary_md
        assert "`mdt_debate`" in summary_md
        assert "1,950" in summary_md

        # Chart renders a valid non-empty PNG file
        chart_path = bench.generate_benchmark_chart(summaries, output_dir / "benchmark_chart.png")
        assert chart_path.is_file()
        raw_png = chart_path.read_bytes()
        assert len(raw_png) > 1000
        assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")

    async def test_rejudge_updates_existing_checkpoints_without_inference(
        self,
        tmp_path: Path,
    ) -> None:
        bench = _load_benchmark_module()

        assert bench.parse_args([]).rejudge is False
        assert bench.parse_args(["--limit", "3", "--rejudge"]).rejudge is True

        cases = [
            bench.BenchmarkCase(
                case_id="medqa-00960",
                vignette=(
                    "A 45-year-old factory worker presents with headache, dizziness, elevated "
                    "hemoglobin, and carboxyhemoglobinemia."
                ),
                ground_truth="Toxic exposure",
            ),
        ]
        output_dir = tmp_path / "rejudge_results"
        jsonl_path = output_dir / "runs.jsonl"

        existing_mdt = bench.BenchmarkRunRecord(
            case_id="medqa-00960",
            mode="mdt_debate",
            ground_truth="Toxic exposure",
            predicted_differential=[
                "Carbon monoxide poisoning / Chronic environmental hypoxia",
                "Polycythemia vera",
            ],
            top1_match=False,
            top3_match=False,
            matched_diagnosis="",
            judge_rationale="Old overly strict judge verdict.",
            latency_seconds=78.105,
            prompt_tokens=17118,
            completion_tokens=4011,
            total_tokens=21129,
            judge_tokens=338,
            retrieved_chunks_count=5,
            model="gemini-2.5-flash",
            timestamp_utc="2026-12-10T17:38:38+00:00",
        )
        other_case_record = bench.BenchmarkRunRecord(
            case_id="medqa-00130",
            mode="baseline_single_llm",
            ground_truth="Biliary atresia",
            predicted_differential=["Biliary atresia"],
            top1_match=True,
            top3_match=True,
            matched_diagnosis="Biliary atresia",
            judge_rationale="Exact match.",
            latency_seconds=1.325,
            prompt_tokens=329,
            completion_tokens=145,
            total_tokens=474,
            judge_tokens=315,
            retrieved_chunks_count=0,
            model="gemini-2.5-flash",
            timestamp_utc="2026-12-10T17:33:31+00:00",
        )
        bench.append_checkpoint_record(jsonl_path, other_case_record)
        bench.append_checkpoint_record(jsonl_path, existing_mdt)

        llm = _FakeLLMClient(bench)
        rejudged_records = await bench.rejudge_benchmark(
            cases,
            modes=("mdt_debate",),
            output_dir=output_dir,
            llm_client=llm,  # type: ignore[arg-type]
        )

        # Only the judge ran; zero baseline inference calls occurred
        assert len(llm.differential_calls) == 0
        assert len(llm.judge_calls) == 1
        assert len(rejudged_records) == 1

        updated = rejudged_records[0]
        assert updated.top1_match is True
        assert updated.top3_match is True
        assert "Carbon monoxide poisoning" in updated.matched_diagnosis
        # Original inference metrics remain untouched
        assert updated.latency_seconds == pytest.approx(78.105)
        assert updated.prompt_tokens == 17118
        assert updated.completion_tokens == 4011
        assert updated.total_tokens == 21129
        assert updated.retrieved_chunks_count == 5
        assert updated.judge_tokens == 105

        # runs.jsonl was rewritten cleanly while preserving unrelated checkpointed records
        persisted = bench.load_checkpoint_records(jsonl_path)
        assert len(persisted) == 2
        assert persisted[("medqa-00960", "mdt_debate")].top1_match is True
        assert persisted[("medqa-00130", "baseline_single_llm")].total_tokens == 474

        # Summary and chart regenerate cleanly from re-judged records
        summaries = bench.aggregate_mode_summaries(rejudged_records, modes=("mdt_debate",))
        summary_md = bench.generate_summary_markdown(summaries, rejudged_records, cases)
        summary_path = output_dir / "summary.md"
        summary_path.write_text(summary_md, encoding="utf-8")
        chart_path = bench.generate_benchmark_chart(summaries, output_dir / "benchmark_chart.png")
        assert "100.0% (1/1)" in summary_path.read_text(encoding="utf-8")
        assert chart_path.is_file()
        assert chart_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    def test_benchmark_module_adheres_to_rules(self) -> None:
        script_path = Path(__file__).resolve().parents[1] / "eval" / "benchmark.py"
        tree = ast.parse(script_path.read_text(encoding="utf-8"))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "re", "benchmark.py must not import regex `re`"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "re", "benchmark.py must not import from `re`"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id != "print", "benchmark.py must not call print()"
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr != "sleep", "benchmark.py must not call sleep()"
