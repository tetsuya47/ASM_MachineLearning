"""Offline synthetic Data Readiness reports; no source or dataset approval."""

from .assessment import assess_offline_data_readiness, assessment_to_dict
from .coverage import (
    CoverageWindow, RetrievalChunk, RetrievalScopeEvidence, build_coverage_report,
)
from .evidence import (
    CANONICALIZATION_VERSION, SPECIFICATION_VERSION, build_evidence_package, canonical_digest,
    canonical_json, package_to_dict, verify_evidence_binding,
)
from .quality import ReadinessException, build_quality_report

__all__ = [
    "assess_offline_data_readiness", "assessment_to_dict",
    "CoverageWindow", "RetrievalChunk", "RetrievalScopeEvidence", "ReadinessException",
    "build_coverage_report", "build_quality_report", "CANONICALIZATION_VERSION",
    "SPECIFICATION_VERSION", "build_evidence_package", "canonical_digest", "canonical_json",
    "package_to_dict", "verify_evidence_binding",
]
