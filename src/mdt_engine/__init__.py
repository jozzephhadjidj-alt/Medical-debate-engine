"""Modular Multidisciplinary Team (MDT) medical debate engine package."""

from mdt_engine.config import Settings, configure_logging, get_settings
from mdt_engine.crit import CritEngine, compute_crit_scores
from mdt_engine.graph import (
    MDTDebateEngine,
    MedicalGraphState,
    NodeTelemetry,
    SessionSnapshot,
    compute_debate_balance_ratio,
)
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
    DirectiveAction,
    DiscussionEntry,
    DiscussionEntryType,
    DiscussionRole,
    DoctorTurn,
    HitlAction,
    InitialDifferential,
    PrioritizedDiagnosis,
    RetrievedChunk,
    RoundEvaluation,
)

__version__ = "0.1.0"

__all__ = [
    "ArgumentValidation",
    "ConsensusReport",
    "CritBreakdown",
    "CritEngine",
    "DifferentialItem",
    "DirectiveAction",
    "DiscussionEntry",
    "DiscussionEntryType",
    "DiscussionRole",
    "DoctorTurn",
    "HitlAction",
    "InitialDifferential",
    "KnowledgeBaseNotFoundError",
    "LLMClient",
    "LLMResponseError",
    "LocalSentenceTransformerEmbedder",
    "MDTDebateEngine",
    "MedicalGraphState",
    "MedicalRetriever",
    "NodeTelemetry",
    "PrioritizedDiagnosis",
    "RetrievedChunk",
    "RoundEvaluation",
    "SessionSnapshot",
    "Settings",
    "StructuredResponse",
    "TokenUsage",
    "__version__",
    "compute_crit_scores",
    "compute_debate_balance_ratio",
    "configure_logging",
    "format_context_for_prompt",
    "get_settings",
    "retrieve",
]
