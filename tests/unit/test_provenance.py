"""Synthetic provenance only; no source is contacted and no timestamp inferred."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.provenance import ProviderProvenance


def synthetic_values(**changes):
    values = dict(
        provider_id="synthetic", provider_name="Synthetic test source",
        source_record_id="synthetic-1",
        retrieved_at=datetime(2025, 1, 7, 9, tzinfo=timezone.utc),
    )
    values.update(changes)
    return values


def test_retrieval_never_defaults_availability():
    provenance = ProviderProvenance(**synthetic_values())
    assert provenance.available_at is None
    assert provenance.availability_basis is None
    assert provenance.availability_evidence is None


@pytest.mark.parametrize("field", ["provider_id", "provider_name", "source_record_id"])
def test_identity_requires_nonempty_text(field):
    with pytest.raises(ContractError) as error:
        ProviderProvenance(**synthetic_values(**{field: " "}))
    assert error.value.code == "INVALID_PROVENANCE"


@pytest.mark.parametrize("field", ["retrieved_at", "available_at"])
def test_provenance_rejects_timezone_naive_timestamp(field):
    with pytest.raises(ContractError) as error:
        ProviderProvenance(**synthetic_values(**{field: datetime(2025, 1, 6, 9)}))
    assert error.value.code == "INVALID_TIMESTAMP"


def test_equal_retrieval_and_availability_still_requires_evidence():
    values = synthetic_values()
    with pytest.raises(ContractError) as error:
        ProviderProvenance(**values, available_at=values["retrieved_at"])
    assert error.value.code == "AVAILABILITY_EVIDENCE_REQUIRED"


def test_historical_availability_is_preserved_only_with_explicit_evidence():
    available = datetime(2025, 1, 6, 9, tzinfo=timezone.utc)
    provenance = ProviderProvenance(
        **synthetic_values(), available_at=available,
        availability_basis="Synthetic point-in-time test scenario",
        availability_evidence="synthetic-test-evidence-1",
    )
    assert provenance.available_at == available
    assert provenance.available_at < provenance.retrieved_at
    with pytest.raises(FrozenInstanceError):
        provenance.provider_id = "changed"


def test_partial_availability_evidence_is_not_enough():
    with pytest.raises(ContractError):
        ProviderProvenance(
            **synthetic_values(),
            available_at=datetime(2025, 1, 6, 9, tzinfo=timezone.utc),
            availability_basis="Synthetic scenario without supporting evidence",
        )
