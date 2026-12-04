"""Recursive supplied-evidence and cutoff regression tests; no data I/O."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.lineage import SourceLineageCatalog, checked_source_lineage
from asm_ml.forecasting.training import _training_boundary_evidence
from asm_ml.serving import assess_inference_eligibility
from contract.test_model_lineage import with_lineage
from unit.test_daily_training import synthetic_dataset
from unit.test_inference_governance import (
    AVAILABLE, EVENT, H, NOW, RETRIEVED, assess, catalog, model, request, snapshot,
)


def changed_record(value, **changes):
    key, record = next(iter(value.entries.items()))
    return SourceLineageCatalog({**value.entries, key: replace(record, **changes)})


def invalid(operation):
    with pytest.raises(ContractError) as error:
        operation()
    assert error.value.code == "INVALID_INFERENCE_GOVERNANCE"


@pytest.mark.parametrize("boundary", ["model", "snapshot"])
@pytest.mark.parametrize("level,field,value", [
    ("catalog", "schema_version", "99.0.0"),
    ("record", "schema_version", "99.0.0"),
    ("record", "content_digest", "b" * 64),
    ("identity", "schema_version", "99.0.0"),
    ("identity", "content_digest", "b" * 64),
    ("identity", "price_scale", "1"),
    ("provenance", "schema_version", "99.0.0"),
    ("provenance", "provider_id", "contradictory-provider"),
    ("provenance", "available_at", datetime(2026, 12, 3)),
    ("record", "event_time", datetime(2026, 12, 3)),
    ("record", "finalized_at", datetime(2026, 12, 3)),
    ("provenance", "retrieved_at", datetime(2026, 12, 3)),
    ("record", "identity", {}),
    ("record", "provenance", {}),
    ("record", "evidence", {"untyped": object()}),
])
def test_each_boundary_revalidates_nested_schema_types_and_recorded_bindings(boundary, level, field, value):
    supplied = model() if boundary == "model" else snapshot()
    lineage = supplied.lineage
    record = next(iter(lineage.entries.values()))
    target = {"catalog": lineage, "record": record, "identity": record.identity,
              "provenance": record.provenance}[level]
    object.__setattr__(target, field, value)
    arguments = {boundary: supplied}
    invalid(lambda: assess_inference_eligibility(request(), assessed_at=NOW, **arguments))


def test_new_parent_digest_cannot_launder_stale_nested_record_digest():
    supplied = catalog()
    record = next(iter(supplied.entries.values()))
    object.__setattr__(record.identity, "vintage_id", "changed-after-construction")
    rehashed_parent = SourceLineageCatalog(supplied.entries)
    assert rehashed_parent.content_digest != supplied.content_digest
    invalid(lambda: snapshot(lineage=rehashed_parent))


def test_new_parent_digest_cannot_launder_unsupported_nested_provenance_schema():
    supplied = catalog()
    record = next(iter(supplied.entries.values()))
    object.__setattr__(record.provenance, "schema_version", "99.0.0")
    rehashed_parent = SourceLineageCatalog(supplied.entries)
    invalid(lambda: snapshot(lineage=rehashed_parent))


def test_recursive_validation_preserves_missing_legacy_dependencies_without_claiming_completeness():
    value = catalog()
    key = next(iter(value.entries))
    missing = SourceLineageCatalog({key: None})
    checked = checked_source_lineage(missing)
    assert checked.entries[key] is None and checked.completeness == "UNKNOWN"
    result = assess(supplied_snapshot=snapshot(lineage=missing))
    assert {"INPUT_LINEAGE_INCOMPLETE", "INPUT_LINEAGE_TIMESTAMPS_UNKNOWN"} <= set(result.reason_codes)


@pytest.mark.parametrize("offset,blocked", [(timedelta(microseconds=-1), False),
                                         (timedelta(0), False), (timedelta(microseconds=1), True)])
def test_finalization_boundary_is_inclusive_and_independent_from_event_and_availability(offset, blocked):
    value = catalog(finalized=NOW + offset, available=NOW)
    result = assess(supplied_snapshot=snapshot(lineage=value, available_at=NOW))
    assert ("INPUT_FINALIZED_AFTER_CUTOFF" in result.reason_codes) is blocked
    assert "INPUT_EVENT_AFTER_CUTOFF" not in result.reason_codes
    assert "INPUT_AVAILABLE_AFTER_CUTOFF" not in result.reason_codes
    assert result.production_eligible is False


@pytest.mark.parametrize("clock,reason", [("available", "INPUT_AVAILABLE_AFTER_CUTOFF"),
                                          ("retrieved", "INPUT_RETRIEVED_AFTER_CUTOFF")])
@pytest.mark.parametrize("offset,blocked", [(timedelta(0), False), (timedelta(microseconds=1), True)])
def test_nested_dependency_availability_and_retrieval_cannot_hide_behind_snapshot_clocks(clock, reason, offset, blocked):
    # Keep the outer snapshot clocks unchanged to expose a nested dependency.
    result = assess(supplied_snapshot=snapshot(lineage=catalog(**{clock: NOW + offset})))
    assert (reason in result.reason_codes) is blocked
    assert "INPUT_PROVENANCE_MISMATCH" in result.reason_codes


def test_context_dependency_finalized_after_cutoff_is_also_blocked():
    stock, context = catalog(), catalog(symbol="HPG", finalized=NOW + timedelta(microseconds=1))
    value = SourceLineageCatalog(dict(stock.entries) | dict(context.entries))
    result = assess(supplied_snapshot=snapshot(lineage=value))
    assert "INPUT_FINALIZED_AFTER_CUTOFF" in result.reason_codes


@pytest.mark.parametrize("clock", ["event_time", "finalized_at", "available_at", "retrieved_at"])
def test_unknown_nested_clocks_never_become_cutoff_evidence(clock):
    value = catalog()
    if clock in {"event_time", "finalized_at"}:
        value = changed_record(value, **{clock: None})
        result = assess(supplied_snapshot=snapshot(lineage=value))
        assert "INPUT_LINEAGE_TIMESTAMPS_UNKNOWN" in result.reason_codes
    elif clock == "available_at":
        value = catalog(available=None)
        result = assess(supplied_snapshot=snapshot(lineage=value))
        assert {"INPUT_LINEAGE_INCOMPLETE", "INPUT_LINEAGE_TIMESTAMPS_UNKNOWN"} <= set(result.reason_codes)
    else:
        # Provider retrieval is mandatory: a mutated unknown value is malformed.
        record = next(iter(value.entries.values()))
        object.__setattr__(record.provenance, clock, None)
        invalid(lambda: snapshot(lineage=value))


@pytest.mark.parametrize("clock", ["finalized_at", "available_at"])
def test_event_time_cannot_follow_finalization_or_eligibility(clock):
    value = (catalog(finalized=EVENT - timedelta(seconds=1)) if clock == "finalized_at"
             else catalog(available=EVENT - timedelta(seconds=1)))
    result = assess(supplied_snapshot=snapshot(lineage=value))
    assert "INPUT_TIMESTAMP_CONTRADICTION" in result.reason_codes


@pytest.mark.parametrize("offset,contradictory", [(timedelta(microseconds=-1), True),
                                                (timedelta(0), False), (timedelta(microseconds=1), False)])
def test_dependency_cannot_be_available_before_finalization(offset, contradictory):
    result = assess(supplied_snapshot=snapshot(lineage=catalog(finalized=AVAILABLE, available=AVAILABLE + offset)))
    assert ("INPUT_TIMESTAMP_CONTRADICTION" in result.reason_codes) is contradictory


def test_model_training_dependency_cannot_be_available_before_finalization():
    supplied = model()
    key, record = next(iter(supplied.lineage.entries.items()))
    lineage = SourceLineageCatalog({key: replace(record, finalized_at=record.provenance.available_at + timedelta(microseconds=1))})
    assert "MODEL_TIMESTAMP_CONTRADICTION" in assess(supplied_model=replace(supplied, lineage=lineage)).reason_codes


@pytest.mark.parametrize("field,value", [("interval", "5m"), ("instrument_type", "INDEX")])
def test_matching_source_identities_cannot_make_an_incompatible_daily_source_valid(field, value):
    def altered(lineage):
        key, record = next(iter(lineage.entries.items()))
        return SourceLineageCatalog({key: replace(record, identity=replace(record.identity, **{field: value}))})
    supplied_model = model()
    supplied_input = snapshot()
    result = assess(supplied_model=replace(supplied_model, lineage=altered(supplied_model.lineage)),
                    supplied_snapshot=replace(supplied_input, lineage=altered(supplied_input.lineage)))
    assert {"MODEL_SOURCE_MISMATCH", "INPUT_SOURCE_MISMATCH"} <= set(result.reason_codes)


def test_cutoff_and_all_dependency_clocks_normalize_equivalent_offsets_to_utc():
    local = timezone(timedelta(hours=7))
    first = snapshot(available_at=NOW, lineage=catalog(finalized=NOW, available=NOW))
    second = snapshot(event_time=EVENT.astimezone(local), available_at=NOW.astimezone(local),
                      retrieved_at=RETRIEVED.astimezone(local), lineage=catalog(
                          event=EVENT.astimezone(local), available=NOW.astimezone(local),
                          retrieved=RETRIEVED.astimezone(local), finalized=NOW.astimezone(local)))
    assert first.content_digest == second.content_digest
    result = assess(command=request(prediction_as_of=NOW.astimezone(local)), supplied_snapshot=second)
    assert "INPUT_FINALIZED_AFTER_CUTOFF" not in result.reason_codes
    record = next(iter(second.lineage.entries.values()))
    assert record.finalized_at.tzinfo is record.event_time.tzinfo is timezone.utc


@pytest.mark.parametrize("references,reason", [
    ({"dataset_ref": "wrong-dataset"}, "INPUT_DATASET_MISMATCH"),
    ({"snapshot_ref": "wrong-snapshot"}, "INPUT_SNAPSHOT_REFERENCE_MISMATCH"),
    ({"lineage_ref": "wrong-lineage"}, "INPUT_LINEAGE_REFERENCE_MISMATCH"),
])
def test_requested_references_are_compared_with_supplied_snapshot_evidence(references, reason):
    assert reason in assess(command=request(**references)).reason_codes


def test_matching_requested_references_remain_metadata_only_with_fixed_runtime_block():
    supplied = snapshot()
    result = assess(command=request(dataset_ref=supplied.dataset_id, snapshot_ref=supplied.snapshot_id,
                                   lineage_ref=supplied.lineage.content_digest), supplied_snapshot=supplied)
    assert not any("REFERENCE_MISMATCH" in code for code in result.reason_codes)
    assert result.runtime_gate == "BLOCKED" and result.executed_lineage_ref is None


@pytest.mark.parametrize("clock", ["event", "finalized", "available", "retrieved"])
def test_model_training_boundary_checks_every_dependency_clock(clock):
    late = catalog(**{clock: NOW})
    result = assess(supplied_model=model(lineage=late))
    assert "MODEL_DEPENDENCY_AFTER_TRAINING" in result.reason_codes


@pytest.fixture(scope="module")
def recorded_model():
    partition = with_lineage(synthetic_dataset().train)
    evidence = _training_boundary_evidence(partition)
    return model(dataset_id=partition.dataset_id, schema_digest=partition.schema_digest,
                 feature_version=partition.feature_version, feature_names=partition.feature_names,
                 trained_through=evidence.trained_through, lineage=partition.lineage, training_evidence=evidence)


def test_model_metadata_cannot_advance_recorded_training_watermark(recorded_model):
    recorded = recorded_model
    assert "MODEL_TRAINING_EVIDENCE_MISSING" not in assess(supplied_model=recorded).reason_codes
    invalid(lambda: replace(recorded, trained_through=NOW))
    invalid(lambda: replace(recorded, lineage=catalog()))


@pytest.mark.parametrize("field,value", [("dataset_id", "different-dataset"), ("schema_digest", H),
                                         ("feature_version", "different-version"), ("feature_names", ("other",))])
def test_training_evidence_binds_dataset_and_feature_references(recorded_model, field, value):
    invalid(lambda: replace(recorded_model, **{field: value}))


def test_changed_nested_training_evidence_is_rejected_at_preflight(recorded_model):
    recorded = replace(recorded_model, training_evidence=replace(recorded_model.training_evidence))
    object.__setattr__(recorded.training_evidence, "content_digest", "b" * 64)
    invalid(lambda: assess(supplied_model=recorded))
