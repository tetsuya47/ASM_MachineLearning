"""Immutable provider identity and evidence-backed availability metadata."""

from dataclasses import dataclass
from datetime import datetime

from asm_ml.core.errors import ContractError


@dataclass(frozen=True, slots=True)
class ProviderProvenance:
    """Metadata supplied by an adapter; no timestamps are manufactured here.

    Availability can precede retrieval of a historical record only when the
    caller supplies a documented basis and evidence. Equal timestamps also
    require that evidence; retrieval alone never establishes availability.
    """

    provider_id: str
    provider_name: str
    source_record_id: str
    retrieved_at: datetime
    available_at: datetime | None = None
    availability_basis: str | None = None
    availability_evidence: str | None = None
    schema_version: str = "1.0.0"

    def __post_init__(self) -> None:
        for name in ("provider_id", "provider_name", "source_record_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ContractError(
                    "INVALID_PROVENANCE", "Provider identity must be non-empty.",
                    field=name,
                )
        if self.schema_version != "1.0.0":
            raise ContractError(
                "UNSUPPORTED_SCHEMA_VERSION", "Unsupported provenance schema version.",
                field="schema_version",
            )
        for name in ("retrieved_at", "available_at"):
            value = getattr(self, name)
            if value is None and name == "available_at":
                continue
            if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
                raise ContractError(
                    "INVALID_TIMESTAMP", "Provenance timestamps must be timezone-aware.",
                    field=name,
                )
        for name in ("availability_basis", "availability_evidence"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ContractError(
                    "INVALID_AVAILABILITY_EVIDENCE", "Availability evidence must be non-empty text.",
                    field=name,
                )
        if self.available_at is not None and not (
            self.availability_basis and self.availability_evidence
        ):
            raise ContractError(
                "AVAILABILITY_EVIDENCE_REQUIRED",
                "Availability requires an explicit basis and supporting evidence.",
                field="available_at",
            )


__all__ = ["ProviderProvenance"]
