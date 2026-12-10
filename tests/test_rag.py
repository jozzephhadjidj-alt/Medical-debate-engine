"""Offline unit tests for persistent ChromaDB RAG retrieval, ingestion, and citations."""

from __future__ import annotations

import importlib.util
import math
import re
import sys
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import chromadb
import pytest
from chromadb.api.client import SharedSystemClient

from mdt_engine.rag import (
    INGEST_COMMAND,
    KnowledgeBaseNotFoundError,
    MedicalRetriever,
    format_context_for_prompt,
    retrieve,
)
from mdt_engine.schemas import RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EMBED_DIM = 64


def _load_ingest_module() -> Any:
    """Import scripts/ingest_corpus.py without modifying global sys.path."""
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ingest_corpus.py"
    spec = importlib.util.spec_from_file_location("ingest_corpus", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fake_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Deterministic offline bag-of-words L2-normalized embedding function."""
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * _EMBED_DIM
        tokens = _TOKEN_RE.findall(text.lower())
        for token in tokens:
            bucket = zlib.crc32(token.encode("utf-8")) % _EMBED_DIM
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        else:
            vec[0] = 1.0
        vectors.append(vec)
    return vectors


SAMPLE_RECORDS = [
    {
        "doc_id": "medquad-00001",
        "Question": "What are the symptoms of Bacterial Meningitis?",
        "Answer": (
            "Acute bacterial meningitis presents with sudden fever, severe headache, "
            "neck stiffness, photophobia, and positive Kernig sign. Diagnostic lumbar "
            "puncture shows elevated CSF neutrophils and low CSF glucose."
        ),
        "qtype": "symptoms",
    },
    {
        "doc_id": "medquad-00002",
        "Question": "How is Bronchial Asthma diagnosed?",
        "Answer": (
            "Bronchial asthma causes episodic wheezing, chest tightness, and cough "
            "worse at night. Spirometry demonstrating reversible airflow obstruction "
            "after bronchodilator inhalation confirms the diagnosis."
        ),
        "qtype": "exams and tests",
    },
    {
        "doc_id": "medquad-00003",
        "Question": "What are the clinical features of Type 1 Diabetes Mellitus?",
        "Answer": (
            "Type 1 diabetes mellitus is characterized by polyuria, polydipsia, "
            "unexplained weight loss, hyperglycemia, and risk of diabetic ketoacidosis."
        ),
        "qtype": "information",
    },
]


class TestPersistentRAG:
    def test_index_persist_reload_and_retrieval_ordering(self, tmp_path: Path) -> None:
        ingest_mod = _load_ingest_module()
        db_dir = tmp_path / "chroma_db"
        collection_name = "test_medical_kb"

        indexed_count = ingest_mod.ingest_records(
            SAMPLE_RECORDS,
            persist_dir=db_dir,
            collection_name=collection_name,
            embedding_function=fake_embedder,
            limit=10,
        )
        assert indexed_count == 3

        # Clear ChromaDB's in-process client cache to verify true on-disk persistence.
        SharedSystemClient.clear_system_cache()

        retriever = MedicalRetriever(
            persist_dir=db_dir,
            collection_name=collection_name,
            embedding_function=fake_embedder,
        )
        results = retriever.retrieve(
            "fever severe headache neck stiffness photophobia Kernig meningitis",
            top_k=3,
        )

        assert len(results) == 3
        assert all(isinstance(chunk, RetrievedChunk) for chunk in results)
        assert results[0].source_id == "medquad-00001#chunk-0"
        assert results[0].title == "What are the symptoms of Bacterial Meningitis?"
        assert results[0].source == "MedQuAD (symptoms)"
        assert "lumbar puncture" in results[0].content.lower()

        scores = [chunk.score for chunk in results]
        assert scores == sorted(scores, reverse=True)
        assert results[0].score > results[1].score
        assert all(0.0 <= score <= 1.0 for score in scores)

        # Verify module-level retrieve() helper and top_k behavior.
        top_one = retrieve(
            "spirometry wheezing bronchodilator asthma",
            top_k=1,
            persist_dir=db_dir,
            collection_name=collection_name,
            embedding_function=fake_embedder,
        )
        assert len(top_one) == 1
        assert top_one[0].source_id == "medquad-00002#chunk-0"

        # Requesting more results than indexed chunks caps cleanly.
        oversized = retrieve(
            "polyuria polydipsia hyperglycemia diabetes",
            top_k=25,
            persist_dir=db_dir,
            collection_name=collection_name,
            embedding_function=fake_embedder,
        )
        assert len(oversized) == 3
        assert oversized[0].source_id == "medquad-00003#chunk-0"

    def test_retrieve_validates_inputs(self, tmp_path: Path) -> None:
        retriever = MedicalRetriever(
            persist_dir=tmp_path / "unused",
            collection_name="medical_knowledge_base",
            embedding_function=fake_embedder,
        )
        with pytest.raises(ValueError, match="non-empty"):
            retriever.retrieve("   ")
        with pytest.raises(ValueError, match="top_k"):
            retriever.retrieve("fever", top_k=0)
        with pytest.raises(ValueError, match="min_score"):
            retriever.retrieve("fever", min_score=-0.1)
        with pytest.raises(ValueError, match="min_score"):
            retriever.retrieve("fever", min_score=1.1)

    def test_retrieve_deduplicates_by_doc_id_and_normalized_title(self, tmp_path: Path) -> None:
        ingest_mod = _load_ingest_module()
        db_dir = tmp_path / "dedup_chroma_db"
        collection_name = "dedup_medical_kb"

        long_cardio_answer = " ".join(
            f"Segment {i}: Acute myocardial infarction causes substernal chest pain, "
            "diaphoresis, ST-elevation, and elevated cardiac troponin."
            for i in range(18)
        )
        records = [
            {
                "doc_id": "cardio-001",
                "Question": "What are the symptoms of Acute Myocardial Infarction?",
                "Answer": long_cardio_answer,
                "qtype": "symptoms",
            },
            {
                "doc_id": "cardio-dup-title",
                "Question": "  what are the symptoms of   acute myocardial infarction? ",
                "Answer": (
                    "Chest pain, ST-elevation, and troponin rise characterize acute myocardial "
                    "infarction in emergency cardiology."
                ),
                "qtype": "information",
            },
            {
                "doc_id": "pulm-001",
                "Question": "What are the signs of Pulmonary Embolism?",
                "Answer": (
                    "Pulmonary embolism presents with acute pleuritic chest pain, dyspnea, "
                    "tachycardia, and hypoxia."
                ),
                "qtype": "symptoms",
            },
            {
                "doc_id": "neuro-001",
                "Question": "What are the symptoms of Subarachnoid Hemorrhage?",
                "Answer": (
                    "Subarachnoid hemorrhage presents with sudden thunderclap headache, "
                    "neck stiffness, and photophobia."
                ),
                "qtype": "symptoms",
            },
        ]

        indexed_count = ingest_mod.ingest_records(
            records,
            persist_dir=db_dir,
            collection_name=collection_name,
            embedding_function=fake_embedder,
            limit=10,
            chunk_size=300,
            chunk_overlap=40,
        )
        assert indexed_count >= 5

        retriever = MedicalRetriever(
            persist_dir=db_dir,
            collection_name=collection_name,
            embedding_function=fake_embedder,
        )
        results = retriever.retrieve(
            "substernal chest pain diaphoresis ST-elevation troponin myocardial infarction",
            top_k=3,
        )

        assert len(results) == 3
        doc_ids = [chunk.source_id.split("#chunk-", 1)[0] for chunk in results]
        normalized_titles = [" ".join(chunk.title.lower().split()) for chunk in results]
        assert len(set(doc_ids)) == 3
        assert len(set(normalized_titles)) == 3
        assert doc_ids[0] in {"cardio-001", "cardio-dup-title"}
        assert "pulm-001" in doc_ids
        assert "neuro-001" in doc_ids

    def test_retrieve_min_score_filters_low_similarity_chunks(self, tmp_path: Path) -> None:
        ingest_mod = _load_ingest_module()
        db_dir = tmp_path / "min_score_db"
        collection_name = "min_score_kb"

        ingest_mod.ingest_records(
            SAMPLE_RECORDS,
            persist_dir=db_dir,
            collection_name=collection_name,
            embedding_function=fake_embedder,
            limit=3,
        )
        retriever = MedicalRetriever(
            persist_dir=db_dir,
            collection_name=collection_name,
            embedding_function=fake_embedder,
        )

        all_chunks = retriever.retrieve("bacterial meningitis fever neck stiffness", top_k=3)
        assert len(all_chunks) == 3

        threshold = (all_chunks[0].score + all_chunks[1].score) / 2.0
        filtered = retriever.retrieve(
            "bacterial meningitis fever neck stiffness",
            top_k=3,
            min_score=threshold,
        )
        assert len(filtered) == 1
        assert filtered[0].source_id == all_chunks[0].source_id

        empty = retriever.retrieve(
            "bacterial meningitis fever neck stiffness",
            top_k=3,
            min_score=1.0,
        )
        assert empty == []

    def test_check_health_and_lazy_client_caching(self, tmp_path: Path) -> None:
        ingest_mod = _load_ingest_module()
        db_dir = tmp_path / "cached_chroma_db"
        collection_name = "cached_medical_kb"

        ingest_mod.ingest_records(
            SAMPLE_RECORDS,
            persist_dir=db_dir,
            collection_name=collection_name,
            embedding_function=fake_embedder,
            limit=3,
        )
        SharedSystemClient.clear_system_cache()

        embedder_calls = 0

        def counting_embedder(texts: Sequence[str]) -> list[list[float]]:
            nonlocal embedder_calls
            embedder_calls += 1
            return fake_embedder(texts)

        real_persistent_client = chromadb.PersistentClient
        with patch(
            "mdt_engine.rag.chromadb.PersistentClient",
            side_effect=real_persistent_client,
        ) as client_ctor:
            retriever = MedicalRetriever(
                persist_dir=db_dir,
                collection_name=collection_name,
                embedding_function=counting_embedder,
            )
            assert client_ctor.call_count == 0

            assert retriever.check_health() == 3
            assert embedder_calls == 0
            assert client_ctor.call_count == 1

            results_1 = retriever.retrieve("bacterial meningitis fever", top_k=2)
            results_2 = retriever.retrieve("bronchial asthma wheezing", top_k=2)
            assert len(results_1) == 2
            assert len(results_2) == 2
            assert retriever.check_health() == 3
            assert client_ctor.call_count == 1


class TestKnowledgeBaseErrors:
    def test_missing_directory_raises_clear_error(self, tmp_path: Path) -> None:
        missing_dir = tmp_path / "does_not_exist"
        with pytest.raises(KnowledgeBaseNotFoundError, match=re.escape(INGEST_COMMAND)):
            retrieve(
                "fever and headache",
                persist_dir=missing_dir,
                collection_name="medical_knowledge_base",
                embedding_function=fake_embedder,
            )

    def test_missing_collection_raises_clear_error(self, tmp_path: Path) -> None:
        db_dir = tmp_path / "wrong_collection_db"
        client = chromadb.PersistentClient(path=str(db_dir))
        client.create_collection(name="other_collection", embedding_function=None)

        with pytest.raises(KnowledgeBaseNotFoundError, match=re.escape(INGEST_COMMAND)):
            retrieve(
                "fever and headache",
                persist_dir=db_dir,
                collection_name="medical_knowledge_base",
                embedding_function=fake_embedder,
            )

        retriever = MedicalRetriever(
            persist_dir=db_dir,
            collection_name="medical_knowledge_base",
            embedding_function=fake_embedder,
        )
        with pytest.raises(KnowledgeBaseNotFoundError, match=re.escape(INGEST_COMMAND)):
            retriever.check_health()

    def test_empty_collection_raises_clear_error(self, tmp_path: Path) -> None:
        db_dir = tmp_path / "empty_collection_db"
        client = chromadb.PersistentClient(path=str(db_dir))
        client.create_collection(name="medical_knowledge_base", embedding_function=None)

        with pytest.raises(KnowledgeBaseNotFoundError, match=re.escape(INGEST_COMMAND)):
            retrieve(
                "fever and headache",
                persist_dir=db_dir,
                collection_name="medical_knowledge_base",
                embedding_function=fake_embedder,
            )

        retriever = MedicalRetriever(
            persist_dir=db_dir,
            collection_name="medical_knowledge_base",
            embedding_function=fake_embedder,
        )
        with pytest.raises(KnowledgeBaseNotFoundError, match=re.escape(INGEST_COMMAND)):
            retriever.check_health()


class TestCitationFormatting:
    def test_format_context_for_prompt_produces_numbered_source_blocks(self) -> None:
        chunks = [
            RetrievedChunk(
                source_id="medquad-00001#chunk-0",
                title="Bacterial Meningitis Symptoms",
                source="MedQuAD (symptoms)",
                content="Fever, neck stiffness, and photophobia are classic findings.",
                score=0.9123,
            ),
            RetrievedChunk(
                source_id="medquad-00002#chunk-0",
                title="Lumbar Puncture Findings",
                source="MedQuAD (exams and tests)",
                content="CSF shows neutrophilic pleocytosis and low glucose.",
                score=0.78,
            ),
        ]

        formatted = format_context_for_prompt(chunks)

        assert "[Source 1] Bacterial Meningitis Symptoms" in formatted
        assert "(Source: MedQuAD (symptoms) | ID: medquad-00001#chunk-0 | Relevance: 0.91)" in formatted
        assert "Fever, neck stiffness, and photophobia are classic findings." in formatted
        assert "[Source 2] Lumbar Puncture Findings" in formatted
        assert "(Source: MedQuAD (exams and tests) | ID: medquad-00002#chunk-0 | Relevance: 0.78)" in formatted
        assert formatted.index("[Source 1]") < formatted.index("[Source 2]")

    def test_format_context_for_prompt_empty_input(self) -> None:
        assert format_context_for_prompt([]) == ""


class TestIngestionHelpers:
    def test_idempotent_reingestion_and_skip_existing(self, tmp_path: Path) -> None:
        ingest_mod = _load_ingest_module()
        db_dir = tmp_path / "idempotent_db"
        collection_name = "idempotent_kb"

        first_count = ingest_mod.ingest_records(
            SAMPLE_RECORDS,
            persist_dir=db_dir,
            collection_name=collection_name,
            embedding_function=fake_embedder,
            limit=3,
        )
        assert first_count == 3

        # Re-running with a smaller limit cleanly resets without leaving stale chunks.
        second_count = ingest_mod.ingest_records(
            SAMPLE_RECORDS,
            persist_dir=db_dir,
            collection_name=collection_name,
            embedding_function=fake_embedder,
            limit=2,
        )
        assert second_count == 2

        # Re-running with skip_existing=True preserves the existing collection.
        skipped_count = ingest_mod.ingest_records(
            SAMPLE_RECORDS,
            persist_dir=db_dir,
            collection_name=collection_name,
            embedding_function=fake_embedder,
            limit=3,
            skip_existing=True,
        )
        assert skipped_count == 2

    def test_chunk_text_splits_long_passages_with_overlap(self) -> None:
        ingest_mod = _load_ingest_module()
        paragraph = " ".join(f"Sentence number {i} describes clinical findings." for i in range(40))
        chunks = ingest_mod.chunk_text(paragraph, chunk_size=250, chunk_overlap=40)

        assert len(chunks) > 2
        assert all(len(chunk) <= 250 for chunk in chunks)
        assert "Sentence number 0" in chunks[0]
        assert "Sentence number 39" in chunks[-1]

    def test_select_balanced_records_shuffles_deterministically_across_domains(self) -> None:
        ingest_mod = _load_ingest_module()
        skewed_corpus = [
            {
                "doc_id": f"niddk-{i:03d}",
                "Question": f"What are the symptoms of Kidney Disease {i}?",
                "Answer": f"Renal presentation detail number {i} from NIDDK.",
                "qtype": "symptoms",
            }
            for i in range(25)
        ] + [
            {
                "doc_id": f"specialty-{i:03d}",
                "Question": f"What are the symptoms of Cardiology Neurology Condition {i}?",
                "Answer": f"Cardiopulmonary and neurologic findings detail {i}.",
                "qtype": "symptoms",
            }
            for i in range(25)
        ]

        sample_a = ingest_mod.select_balanced_records(skewed_corpus, limit=12, seed=42)
        sample_b = ingest_mod.select_balanced_records(skewed_corpus, limit=12, seed=42)
        sample_c = ingest_mod.select_balanced_records(skewed_corpus, limit=12, seed=99)

        assert [r["doc_id"] for r in sample_a] == [r["doc_id"] for r in sample_b]
        assert [r["doc_id"] for r in sample_a] != [r["doc_id"] for r in sample_c]
        assert any(r["doc_id"].startswith("specialty-") for r in sample_a)
        assert any(r["doc_id"].startswith("niddk-") for r in sample_a)
