"""Modular Multidisciplinary Team (MDT) medical debate engine package."""

from mdt_engine.config import Settings, configure_logging, get_settings
from mdt_engine.schemas import (
    ArgumentValidation,
    ConsensusReport,
    CritBreakdown,
    DifferentialItem,
    DoctorTurn,
    InitialDifferential,
    PrioritizedDiagnosis,
)

__version__ = "0.1.0"

__all__ = [
    "ArgumentValidation",
    "ConsensusReport",
    "CritBreakdown",
    "DifferentialItem",
    "DoctorTurn",
    "InitialDifferential",
    "PrioritizedDiagnosis",
    "Settings",
    "__version__",
    "configure_logging",
    "get_settings",
]
