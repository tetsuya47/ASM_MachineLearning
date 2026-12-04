"""Training cutoff proofs over generated source samples, without artifact I/O."""

from dataclasses import replace
from datetime import timedelta, timezone

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.lineage import SourceLineageCatalog
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.forecasting import training
from asm_ml.forecasting.stacking import fit_meta_candidate
from asm_ml.forecasting.oof import generate_daily_oof
from asm_ml.forecasting.training import ModelKind, fit_daily_candidate
from asm_ml.forecasting.training import TrainingConfig
from asm_ml.features import MarketContextConfig
from contract.test_model_lineage import with_lineage, _direct_meta_manifest
from unit.test_daily_oof import configuration
from unit.test_daily_training import synthetic_dataset


@pytest.fixture(scope="module")
def train():
    return with_lineage(synthetic_dataset(count=64).train)


@pytest.fixture(scope="module")
def candidate(train):
    return fit_daily_candidate(train, ModelKind.DECISION_TREE, run_id="synthetic-boundary")


def check(code, function):
    with pytest.raises(ContractError) as error:
        function()
    assert error.value.code == code


def changed_catalog(manifest, field, instant):
    key, item = next(iter(manifest.lineage.entries.items()))
    if field in {"available_at", "retrieved_at"}:
        item = replace(item, provenance=replace(item.provenance, **{field: instant}))
    else:
        item = replace(item, **{field: instant})
    return SourceLineageCatalog({**manifest.lineage.entries, key: item})


def test_factory_pins_actual_sample_knowledge_and_source_identity(train, candidate):
    manifest = candidate.manifest
    evidence = manifest.training_evidence
    assert evidence.source_partition is train
    assert evidence.partition_digest == train.content_digest == manifest.train_digest
    assert evidence.lineage_digest == train.lineage.content_digest
    assert evidence.trained_through == manifest.trained_through == max(sample.known_through for sample in train.samples)
    assert not candidate.predict(with_lineage(synthetic_dataset(count=64).validation)).real_readiness_eligible
    assert manifest.acceptance_status == "OFFLINE_CANDIDATE"


@pytest.mark.parametrize("field", ["event_time", "finalized_at", "available_at", "retrieved_at"])
def test_every_dependency_clock_after_boundary_is_rejected(candidate, field):
    manifest = candidate.manifest
    future = manifest.trained_through + timedelta(microseconds=1)
    # Legacy metadata still cannot ignore a present late dependency.
    check("TRAINING_DEPENDENCY_AFTER_BOUNDARY", lambda: replace(
        manifest, training_evidence=None, lineage=changed_catalog(manifest, field, future)))


@pytest.mark.parametrize("field", ["event_time", "finalized_at", "available_at", "retrieved_at"])
@pytest.mark.parametrize("offset", [0, -1])
def test_dependency_clocks_at_or_before_boundary_are_allowed_offline(candidate, field, offset):
    manifest = candidate.manifest
    instant = manifest.trained_through + timedelta(microseconds=offset)
    checked = replace(manifest, training_evidence=None, lineage=changed_catalog(manifest, field, instant))
    assert checked.trained_through == manifest.trained_through
    assert checked.acceptance_status == "OFFLINE_CANDIDATE"


def test_model_metadata_cannot_move_recorded_training_watermark(candidate):
    for offset in (-1, 1):
        check("TRAINING_BOUNDARY_BINDING_MISMATCH", lambda: replace(
            candidate.manifest, trained_through=candidate.manifest.trained_through + timedelta(microseconds=offset)))


def test_offline_prediction_revalidates_mutated_training_metadata(train):
    candidate = fit_daily_candidate(train, ModelKind.DECISION_TREE, run_id="synthetic-mutated-fit")
    object.__setattr__(candidate.manifest, "trained_through", candidate.manifest.trained_through - timedelta(days=1))
    validation = with_lineage(synthetic_dataset(count=64).validation)
    check("TRAINING_BOUNDARY_BINDING_MISMATCH", lambda: candidate.predict(validation))


def test_changing_both_cutoff_and_future_lineage_does_not_legitimize_recorded_fit(candidate):
    manifest = candidate.manifest
    future = manifest.trained_through + timedelta(days=1)
    check("TRAINING_BOUNDARY_BINDING_MISMATCH", lambda: replace(
        manifest, trained_through=future, lineage=changed_catalog(manifest, "finalized_at", future)))


def test_training_evidence_clocks_cannot_be_relabelled_without_actual_samples(candidate):
    evidence = candidate.manifest.training_evidence
    clocks = evidence.sample_clocks[:-1] + ((*evidence.sample_clocks[-1][:2], evidence.trained_through + timedelta(days=1)),)
    check("TRAINING_BOUNDARY_BINDING_MISMATCH", lambda: replace(evidence, sample_clocks=clocks))


def test_training_evidence_checks_actual_nested_samples_after_mutation(candidate):
    evidence = candidate.manifest.training_evidence
    source = replace(evidence.source_partition, samples=tuple(replace(sample) for sample in evidence.source_partition.samples))
    object.__setattr__(source.samples[0], "target", 1 - source.samples[0].target)
    check("TRAINING_BOUNDARY_BINDING_MISMATCH", lambda: replace(evidence, source_partition=source))


def test_compact_evidence_digest_revalidates_source_instead_of_trusting_stored_hash(candidate):
    evidence = replace(candidate.manifest.training_evidence)
    source = replace(evidence.source_partition, samples=tuple(replace(sample) for sample in evidence.source_partition.samples))
    object.__setattr__(evidence, "source_partition", source)
    object.__setattr__(source.samples[0], "target", 1 - source.samples[0].target)
    check("INVALID_EVIDENCE_VALUE", lambda: canonical_digest(evidence))


def test_training_source_cache_never_survives_between_reviews(candidate):
    evidence = replace(candidate.manifest.training_evidence)
    source = replace(evidence.source_partition, samples=tuple(replace(sample) for sample in evidence.source_partition.samples))
    object.__setattr__(evidence, "source_partition", source)
    assert replace(evidence).content_digest == evidence.content_digest
    object.__setattr__(source.samples[0], "target", 1 - source.samples[0].target)
    check("TRAINING_BOUNDARY_BINDING_MISMATCH", lambda: replace(evidence))


@pytest.mark.parametrize("change", [
    {"sample_clocks": ()}, {"sample_clocks": (("VIC", "2025-01-01", "unknown"),)},
    {"schema_version": "2.0.0"}, {"source_partition": "source-ref"}, {"partition_digest": "unknown"},
])
def test_malformed_training_evidence_is_rejected(candidate, change):
    check("INVALID_TRAINING_BOUNDARY", lambda: replace(candidate.manifest.training_evidence, **change))


def test_equivalent_timezone_normalizes_to_utc_without_changing_training_evidence(candidate):
    manifest = candidate.manifest
    local = manifest.trained_through.astimezone(timezone(timedelta(hours=7)))
    checked = replace(manifest, trained_through=local)
    assert checked.trained_through.tzinfo is timezone.utc
    assert checked.content_digest == manifest.content_digest


def test_unknown_clock_stays_unknown_in_offline_metadata(candidate):
    manifest = candidate.manifest
    checked = replace(manifest, training_evidence=None, lineage=changed_catalog(manifest, "finalized_at", None))
    assert checked.lineage_status == "PARTIAL"
    assert checked.acceptance_status == "OFFLINE_CANDIDATE"


@pytest.mark.parametrize("field,value", [("schema_version", "unsupported"), ("knn_neighbors", 0)])
def test_nested_training_config_is_revalidated_by_base_and_meta_manifests(candidate, field, value):
    config = TrainingConfig()
    object.__setattr__(config, field, value)
    check("INVALID_TRAINING_CONFIG", lambda: replace(candidate.manifest, config=config))
    check("INVALID_TRAINING_CONFIG", lambda: replace(_direct_meta_manifest(candidate.manifest), config=config))


def test_mutated_training_config_is_rejected_before_estimator_execution(train, monkeypatch):
    config = TrainingConfig()
    object.__setattr__(config, "schema_version", "unsupported")
    def forbidden_runtime():
        pytest.fail("Estimator execution must not begin for an unsupported nested training config")
    monkeypatch.setattr(training, "_runtime", forbidden_runtime)
    check("INVALID_TRAINING_CONFIG", lambda: fit_daily_candidate(
        train, ModelKind.DECISION_TREE, run_id="synthetic-invalid-training-config", config=config))


@pytest.mark.parametrize("field,value", [("schema_version", "unsupported"), ("bollinger_std", 0.0)])
def test_source_feature_config_is_revalidated_before_estimator_execution(train, monkeypatch, field, value):
    config = replace(train.feature_config)
    object.__setattr__(config, field, value)
    # DatasetPartition derives a fresh digest but historically did not rerun
    # the nested FeatureConfig constructor. The fit boundary must do so.
    source = replace(train, feature_config=config)
    def forbidden_runtime():
        pytest.fail("Estimator execution must not begin for an unsupported nested feature config")
    monkeypatch.setattr(training, "_runtime", forbidden_runtime)
    check("INVALID_FEATURE_CONFIG", lambda: fit_daily_candidate(
        source, ModelKind.DECISION_TREE, run_id="synthetic-invalid-feature-config"))


def test_nested_market_context_config_is_revalidated_before_source_schema_processing(train, candidate):
    context = MarketContextConfig()
    object.__setattr__(context, "schema_version", "unsupported")
    source = replace(train, feature_config=replace(train.feature_config))
    object.__setattr__(source.feature_config, "market_context", context)
    check("INVALID_CONTEXT_CONFIG", lambda: replace(candidate.manifest.training_evidence, source_partition=source))


def test_late_finalization_is_blocked_before_estimator_execution(train, monkeypatch):
    cutoff = max(sample.known_through for sample in train.samples)
    key = next(iter(train.lineage.entries))
    changed = replace(train.lineage.entries[key], finalized_at=cutoff + timedelta(microseconds=1))
    def lineage(item):
        return changed if item is not None and (item.identity.symbol, item.trading_date) == key else item
    samples = tuple(replace(sample, feature_lineages=tuple(lineage(item) for item in sample.feature_lineages),
                            current_lineage=lineage(sample.current_lineage), successor_lineage=lineage(sample.successor_lineage))
                    for sample in train.samples)
    future_source = replace(train, samples=samples, lineage=None)
    def forbidden_runtime():
        pytest.fail("Estimator execution must not begin for future training dependencies")
    monkeypatch.setattr(training, "_runtime", forbidden_runtime)
    check("TRAINING_DEPENDENCY_AFTER_BOUNDARY", lambda: fit_daily_candidate(
        future_source, ModelKind.DECISION_TREE, run_id="synthetic-late-finalization"))


def test_meta_training_lineage_and_sample_watermark_are_bound_end_to_end(train):
    oof = generate_daily_oof(train, configuration(train), run_id="synthetic-training-boundary-oof")
    meta = fit_meta_candidate(oof, run_id="synthetic-training-boundary-meta")
    manifest = meta.manifest
    assert manifest.training_evidence.lineage_digest == train.lineage.content_digest
    assert manifest.training_evidence.partition_digest == train.content_digest
    assert manifest.trained_through == manifest.training_evidence.trained_through
    check("TRAINING_BOUNDARY_BINDING_MISMATCH", lambda: replace(
        manifest, trained_through=manifest.trained_through + timedelta(microseconds=1)))
    future = manifest.trained_through + timedelta(microseconds=1)
    check("TRAINING_DEPENDENCY_AFTER_BOUNDARY", lambda: replace(
        manifest, training_evidence=None, lineage=changed_catalog(manifest, "finalized_at", future)))
