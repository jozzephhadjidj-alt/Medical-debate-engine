"""Modular Multidisciplinary Team (MDT) medical debate engine package."""

from mdt_engine.config import Settings, configure_logging, get_settings
from mdt_engine.crit import CritEngine, compute_crit_scores
from mdt_engine.llm_client import LLMClient, LLMResponseError, StructuredResponse, TokenUsage
from mdt_engine.rag import (
    KnowledgeBaseNotFoundError,
    LocalSentenceTransformerEmbedder,
    MedicalRetriever,
    format_context_for_prompt,
    retrieve,
)
from mdt_engine.schemas import (
    ArgumentValidation,
    ConsensusReport,
    CritBreakdown,
    DifferentialItem,
    DoctorTurn,
    InitialDifferential,
    PrioritizedDiagnosis,
    RetrievedChunk,
)

__version__ = "0.1.0"

__all__ = [
    "ArgumentValidation",
    "ConsensusReport",
    "CritBreakdown",
    "CritEngine",
    "DifferentialItem",
    "DoctorTurn",
    "InitialDifferential",
    "KnowledgeBaseNotFoundError",
    "LLMClient",
    "LLMResponseError",
    "LocalSentenceTransformerEmbedder",
    "MedicalRetriever",
    "PrioritizedDiagnosis",
    "RetrievedChunk",
    "Settings",
    "StructuredResponse",
    "TokenUsage",
    "__version__",
    "compute_crit_scores",
    "configure_logging",
    "format_context_for_prompt",
    "get_settings",
    "retrieve",
]
