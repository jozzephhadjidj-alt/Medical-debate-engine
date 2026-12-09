"""Offline unit tests for Pydantic v2 schemas and configuration settings."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from mdt_engine import (
    ArgumentValidation,
    ConsensusReport,
    CritBreakdown,
    DifferentialItem,
    DoctorTurn,
    InitialDifferential,
    PrioritizedDiagnosis,
    RetrievedChunk,
    Settings,
)


def _sample_supporting_validation() -> ArgumentValidation:
    return ArgumentValidation(
        reason="Positive Kernig sign and fever align strongly with bacterial meningitis.",
        argument_type="supporting",
        gamma=9,
        theta=8,
        justification="Classic meningeal irritation triad supported by clinical exam findings.",
    )


def _sample_counter_validation() -> ArgumentValidation:
    return ArgumentValidation(
        reason="Five-day subacute course without focal deficits could point to viral etiology.",
        argument_type="counter",
        gamma=7,
        theta=7,
        justification="Plausible alternative timeline requiring CSF analysis to differentiate.",
    )


class TestInitialDifferential:
    def test_valid_construction_and_json_round_trip(self) -> None:
        model = InitialDifferential(
            philosophy="occam",
            summary="  Symptoms converge on acute bacterial meningitis.  ",
            diagnoses=[
                DifferentialItem(
                    diagnosis="Acute Bacterial Meningitis",
                    symptom_fit="Fever, persistent headache, neck stiffness, and photophobia.",
                    key_diagnostic_test="Lumbar puncture with CSF Gram stain and culture",
                ),
                DifferentialItem(
                    diagnosis="Viral Meningitis",
                    symptom_fit="Similar meningeal irritation with subacute five-day onset.",
                    key_diagnostic_test="CSF PCR viral panel",
                ),
            ],
        )

        assert model.summary == "Symptoms converge on acute bacterial meningitis."
        payload = model.model_dump_json()
        restored = InitialDifferential.model_validate_json(payload)
        assert restored == model

    def test_rejects_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            InitialDifferential(
                philosophy="hickam",
                summary="Must rule out rare vascular mimics.",
                diagnoses=[
                    DifferentialItem(
                        diagnosis="Cerebral Venous Sinus Thrombosis",
                        symptom_fit="Morning headache with photophobia.",
                        key_diagnostic_test="MR venography",
                    )
                ],
                unexpected_field="nope",
            )

    def test_rejects_empty_and_oversized_diagnosis_lists(self) -> None:
        with pytest.raises(ValidationError):
            InitialDifferential(philosophy="occam", summary="Summary", diagnoses=[])

        item = DifferentialItem(
            diagnosis="Condition",
            symptom_fit="Matches symptoms",
            key_diagnostic_test="Test",
        )
        with pytest.raises(ValidationError):
            InitialDifferential(
                philosophy="hickam",
                summary="Too many items",
                diagnoses=[item] * 6,
            )

    def test_rejects_invalid_philosophy_and_blank_strings(self) -> None:
        with pytest.raises(ValidationError):
            InitialDifferential(
                philosophy="bayesian",
                summary="Summary",
                diagnoses=[
                    DifferentialItem(
                        diagnosis="Meningitis",
                        symptom_fit="Fit",
                        key_diagnostic_test="LP",
                    )
                ],
            )

        with pytest.raises(ValidationError):
            DifferentialItem(
                diagnosis="   ",
                symptom_fit="Matches symptoms",
                key_diagnostic_test="LP",
            )


class TestDoctorTurn:
    def test_valid_turn_defaults_and_round_trip(self) -> None:
        turn = DoctorTurn(
            summary="Bacterial meningitis remains the leading unifying diagnosis.",
            clinical_reasoning="Positive Kernig sign plus fever requires urgent empiric antibiotics.",
            recommended_next_steps=["Blood cultures", "CT head prior to LP if indicated", "Lumbar puncture"],
            current_differential=["Acute Bacterial Meningitis", "Viral Meningitis"],
        )

        assert turn.rebuttal == ""
        assert turn.citations == []
        assert turn.conceded_diagnoses == []

        dumped = turn.model_dump()
        assert dumped["current_differential"] == [
            "Acute Bacterial Meningitis",
            "Viral Meningitis",
        ]
        assert DoctorTurn.model_validate_json(turn.model_dump_json()) == turn

    def test_rejects_empty_required_lists_and_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            DoctorTurn(
                summary="Summary",
                clinical_reasoning="Reasoning",
                recommended_next_steps=[],
                current_differential=["Meningitis"],
            )

        with pytest.raises(ValidationError):
            DoctorTurn(
                summary="Summary",
                clinical_reasoning="Reasoning",
                recommended_next_steps=["LP"],
                current_differential=[],
            )

        with pytest.raises(ValidationError):
            DoctorTurn(
                summary="Summary",
                clinical_reasoning="Reasoning",
                recommended_next_steps=["LP"],
                current_differential=["Meningitis"],
                raw_text="disallowed",
            )


class TestArgumentValidation:
    def test_valid_bounds_and_json_coercion(self) -> None:
        raw_json = json.dumps(
            {
                "reason": "Elevated CRP and ESR support an inflammatory process.",
                "argument_type": "supporting",
                "gamma": "8",
                "theta": 9,
                "justification": "Objective inflammatory markers corroborate clinical suspicion.",
            }
        )
        validation = ArgumentValidation.model_validate_json(raw_json)
        assert validation.gamma == 8
        assert validation.theta == 9

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("gamma", 0),
            ("gamma", 11),
            ("theta", 0),
            ("theta", 11),
            ("argument_type", "neutral"),
        ],
    )
    def test_rejects_out_of_range_scores_and_invalid_type(
        self, field: str, value: int | str
    ) -> None:
        payload = {
            "reason": "Clinical finding",
            "argument_type": "supporting",
            "gamma": 7,
            "theta": 7,
            "justification": "Solid evidence.",
        }
        payload[field] = value
        with pytest.raises(ValidationError):
            ArgumentValidation(**payload)


class TestCritBreakdown:
    def test_valid_breakdown_and_int_to_float_coercion(self) -> None:
        raw_json = json.dumps(
            {
                "claim": "Acute bacterial meningitis is the most likely diagnosis.",
                "supporting_validations": [_sample_supporting_validation().model_dump()],
                "counter_validations": [_sample_counter_validation().model_dump()],
                "supporting_score": 9,
                "counter_penalty": 3,
                "final_score": 6,
            }
        )
        breakdown = CritBreakdown.model_validate_json(raw_json)
        assert isinstance(breakdown.supporting_score, float)
        assert breakdown.final_score == 6.0
        assert CritBreakdown.model_validate_json(breakdown.model_dump_json()) == breakdown

    def test_rejects_mismatched_argument_buckets(self) -> None:
        with pytest.raises(ValidationError, match="supporting_validations"):
            CritBreakdown(
                claim="Main clinical claim",
                supporting_validations=[_sample_counter_validation()],
                counter_validations=[],
                supporting_score=7.5,
                counter_penalty=0.0,
                final_score=7.5,
            )

        with pytest.raises(ValidationError, match="counter_validations"):
            CritBreakdown(
                claim="Main clinical claim",
                supporting_validations=[_sample_supporting_validation()],
                counter_validations=[_sample_supporting_validation()],
                supporting_score=8.0,
                counter_penalty=2.0,
                final_score=6.0,
            )

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("supporting_score", -0.1),
            ("supporting_score", 10.1),
            ("counter_penalty", -1.0),
            ("counter_penalty", 10.5),
            ("final_score", -0.01),
            ("final_score", 10.01),
        ],
    )
    def test_rejects_out_of_bounds_scores(self, field: str, value: float) -> None:
        payload = {
            "claim": "Clinical claim",
            "supporting_score": 8.0,
            "counter_penalty": 2.0,
            "final_score": 6.0,
        }
        payload[field] = value
        with pytest.raises(ValidationError):
            CritBreakdown(**payload)


class TestConsensusReport:
    def test_valid_consensus_report_and_round_trip(self) -> None:
        report = ConsensusReport(
            executive_summary=(
                "The MDT prioritizes acute meningitis while flagging cerebral venous "
                "sinus thrombosis as a must-exclude diagnosis."
            ),
            prioritized_differential=[
                PrioritizedDiagnosis(
                    diagnosis="Acute Bacterial Meningitis",
                    likelihood="High",
                    clinical_rationale="Fever, nuchal rigidity, positive Kernig sign, photophobia.",
                    recommended_next_step="Empiric IV antibiotics and diagnostic lumbar puncture",
                ),
                PrioritizedDiagnosis(
                    diagnosis="Cerebral Venous Sinus Thrombosis",
                    likelihood="Must-exclude",
                    clinical_rationale="Worsening morning headache over 5 days.",
                    recommended_next_step="Urgent MR venography",
                ),
            ],
            recommended_immediate_action=(
                "Obtain blood cultures and initiate empiric IV antibiotics without delaying LP."
            ),
            unresolved_disagreements=[
                "Timing of MR venography relative to initial lumbar puncture."
            ],
        )

        restored = ConsensusReport.model_validate_json(report.model_dump_json())
        assert restored == report

    def test_rejects_invalid_likelihood_and_empty_differential(self) -> None:
        with pytest.raises(ValidationError):
            PrioritizedDiagnosis(
                diagnosis="Meningitis",
                likelihood="Certain",
                clinical_rationale="Strong evidence",
                recommended_next_step="LP",
            )

        with pytest.raises(ValidationError):
            ConsensusReport(
                executive_summary="Summary",
                prioritized_differential=[],
                recommended_immediate_action="Start antibiotics.",
            )


class TestRetrievedChunk:
    def test_valid_chunk_and_json_round_trip(self) -> None:
        chunk = RetrievedChunk(
            source_id="  medquad-00001#chunk-0  ",
            title="  Bacterial Meningitis Symptoms  ",
            source="MedQuAD (symptoms)",
            content="Fever, neck stiffness, and photophobia suggest meningeal irritation.",
            score=0.875,
        )
        assert chunk.source_id == "medquad-00001#chunk-0"
        assert chunk.title == "Bacterial Meningitis Symptoms"
        assert RetrievedChunk.model_validate_json(chunk.model_dump_json()) == chunk

    @pytest.mark.parametrize("bad_score", [-0.01, 1.01])
    def test_rejects_out_of_range_scores_and_extra_fields(self, bad_score: float) -> None:
        with pytest.raises(ValidationError):
            RetrievedChunk(
                source_id="doc-1",
                title="Title",
                source="MedQuAD",
                content="Content",
                score=bad_score,
            )

        with pytest.raises(ValidationError):
            RetrievedChunk(
                source_id="doc-1",
                title="Title",
                source="MedQuAD",
                content="Content",
                score=0.5,
                extra_field="forbidden",
            )


class TestSettings:
    def test_settings_loads_env_overrides(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "ollama")
        monkeypatch.setenv("OLLAMA_MODEL", "llama3.1:8b")
        monkeypatch.setenv("GEMINI_API_KEY", "single-gemini-key")
        monkeypatch.setenv("DEFAULT_CONTENTIOUSNESS", "75")

        settings = Settings(_env_file=None)
        assert settings.llm_provider == "ollama"
        assert settings.ollama_model == "llama3.1:8b"
        assert settings.gemini_api_key.get_secret_value() == "single-gemini-key"
        assert not hasattr(settings, "gemini_api_keys")
        assert settings.default_contentiousness == 75

    def test_settings_rejects_invalid_provider_and_contentiousness(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "invalid-provider")
        with pytest.raises(ValidationError):
            Settings(_env_file=None)

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("DEFAULT_CONTENTIOUSNESS", "150")
        with pytest.raises(ValidationError):
            Settings(_env_file=None)
