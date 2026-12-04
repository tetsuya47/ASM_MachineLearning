"""Synthetic source lineage through candidates, OOF, evaluation and interfaces."""

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from asm_ml.application import ApplicationServices
from asm_ml.config import load_config
from asm_ml.core.errors import ContractError
from asm_ml.data.lineage import RecordLineage, SourceLineageCatalog, SourceSeriesIdentity
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.forecasting import ModelKind, TrainingConfig, evaluate_prediction_batch, fit_asm_candidates, fit_daily_candidate
from asm_ml.forecasting.oof import generate_daily_oof
from asm_ml.forecasting.stacking import MetaManifest, MetaPredictionBatch, evaluate_meta_prediction_batch, fit_meta_candidate
from asm_ml.mcp import MCPToolDispatcher
from asm_ml.registry import CandidateRegistry
from asm_ml.serving import DailyPredictionRequest, DailyPredictionService
from interface_test_helpers import run_async
from unit.test_application_services import payload
from unit.test_daily_oof import configuration
from unit.test_daily_training import synthetic_dataset


def with_lineage(partition, **identity_changes):
    """Attach declared generated lineage to the existing approved ML fixture."""
    def lineage(symbol, session, provenance):
        identity = SourceSeriesIdentity(
            provider_id=provenance.provider_id, service_id="synthetic-daily", symbol=symbol,
            source_symbol=symbol, instrument_type="STOCK", exchange="SYNTHETIC_EXCHANGE",
            currency="VND", price_unit="VND", price_scale=Decimal("1"), volume_unit="shares",
            adjustment_policy="unadjusted", adjustment_version="synthetic-v1",
            mapping_version="synthetic-v1", normalization_version="synthetic-v2",
            vintage_id="synthetic-vintage", interval="1d", source_resolution="1D",
        )
        identity = replace(identity, **identity_changes)
        return RecordLineage(identity, raw_record_id=provenance.source_record_id,
                             raw_record_digest=canonical_digest({"synthetic_key": (symbol, session)}),
                             provenance=provenance, trading_date=session, validation_version="synthetic-strict-v2",
                             event_time=provenance.available_at, finalized_at=provenance.available_at,
                             evidence={"origin": "generated fixture"}, transformation={"operation": "synthetic normalization"})
    samples = []
    for sample in partition.samples:
        prefix = tuple(lineage(sample.symbol, session, provenance)
                       for session, provenance in zip(sample.source_sessions, sample.feature_provenance))
        samples.append(replace(sample, feature_lineages=prefix, current_lineage=prefix[-1],
                               successor_lineage=lineage(sample.symbol, sample.target_end_session, sample.successor_provenance)))
    return replace(partition, samples=tuple(samples), lineage=None)


@pytest.fixture(scope="module")
def source():
    dataset = synthetic_dataset(count=64)
    return with_lineage(dataset.train), with_lineage(dataset.validation)


@pytest.fixture(scope="module")
def candidates(source):
    return fit_asm_candidates(source[0], run_id="synthetic-lineage-base", config=TrainingConfig(forest_estimators=4))


def test_candidate_and_evaluation_retain_separate_exact_dependency_closures(source, candidates):
    train, validation = source
    for candidate in candidates.values():
        assert candidate.manifest.lineage.content_digest == train.lineage.content_digest
        assert candidate.manifest.lineage_status == "COMPLETE"
        assert len(next(iter(candidate.manifest.lineage.source_catalog.values())).series_identity) == 17
        batch = candidate.predict(validation)
        report = evaluate_prediction_batch(batch)
        assert batch.lineage.content_digest == validation.lineage.content_digest
        assert batch.lineage.content_digest != candidate.manifest.lineage.content_digest
        assert report.training_lineage.content_digest == train.lineage.content_digest
        assert report.evaluation_lineage.content_digest == validation.lineage.content_digest
        assert (report.dataset_id, report.panel_digest, report.schema_digest, report.partition_digest) == (
            train.dataset_id, train.panel_digest, train.schema_digest, validation.content_digest)
        assert not report.real_readiness_eligible


def test_legacy_inputs_retain_explicit_unknown_lineage_without_invented_sources():
    dataset = synthetic_dataset()
    candidate = fit_daily_candidate(dataset.train, ModelKind.DECISION_TREE, run_id="legacy-lineage")
    assert candidate.manifest.lineage_status == "UNKNOWN"
    assert not candidate.manifest.lineage.source_catalog
    assert all(item is None for item in candidate.manifest.lineage.entries.values())
    assert replace(candidate.manifest, lineage=None).lineage_status == "UNKNOWN"
    assert candidate.predict(dataset.validation).lineage_status == "UNKNOWN"


def test_canonical_catalog_hash_retains_typed_keys_order_and_record_evidence(source):
    catalog = source[0].lineage
    reversed_catalog = SourceLineageCatalog(dict(reversed(tuple(catalog.entries.items()))))
    assert canonical_digest(reversed_catalog) == canonical_digest(catalog)
    key, record = next(iter(catalog.entries.items()))
    changed = SourceLineageCatalog({**catalog.entries, key: replace(
        record, transformation={**record.transformation, "revision": "synthetic-v2"})})
    assert canonical_digest(changed) != canonical_digest(catalog)
    assert changed.content_digest != catalog.content_digest


def test_catalog_support_does_not_relax_general_mapping_key_contract():
    with pytest.raises(ContractError) as error:
        canonical_digest({("VIC", source_clock().date()): None})
    assert error.value.code == "INVALID_EVIDENCE_VALUE"


def _forget_lineage(partition, symbol=None):
    samples = tuple(replace(sample, feature_lineages=None, current_lineage=None, successor_lineage=None)
                    if symbol is None or sample.symbol == symbol else sample for sample in partition.samples)
    return replace(partition, samples=samples, lineage=None)


@pytest.mark.parametrize("symbol", [None, "VIC"])
def test_known_source_lineage_cannot_be_discarded_in_heldout_inputs(source, candidates, symbol):
    changed = _forget_lineage(source[1], symbol)
    with pytest.raises(ContractError) as error:
        candidates[ModelKind.DECISION_TREE].predict(changed)
    assert error.value.code == "MODEL_SERIES_LINEAGE_MISMATCH"


def test_unknown_training_lineage_cannot_acquire_unbound_heldout_identity(source):
    legacy = fit_daily_candidate(_forget_lineage(source[0]), ModelKind.DECISION_TREE,
                                 run_id="synthetic-unknown-binding")
    with pytest.raises(ContractError) as error:
        legacy.predict(source[1])
    assert error.value.code == "MODEL_SERIES_LINEAGE_MISMATCH"


@pytest.mark.parametrize("mode", ["empty", "missing_key", "future_session"])
def test_model_manifest_catalog_must_cover_training_keys_and_outcome_boundary(candidates, mode):
    manifest = candidates[ModelKind.DECISION_TREE].manifest
    entries = dict(manifest.lineage.entries)
    if mode == "empty":
        entries.clear()
    elif mode == "missing_key":
        del entries[manifest.train_keys[0]]
    else:
        entries[manifest.train_keys[0][0], manifest.target_end_session + timedelta(days=1)] = None
    with pytest.raises(ContractError) as error:
        replace(manifest, lineage=SourceLineageCatalog(entries))
    assert error.value.code == "MODEL_LINEAGE_BINDING_MISMATCH"


@pytest.mark.parametrize("name,value", [("exchange", "OTHER_EXCHANGE"), ("currency", "USD"),
                                          ("adjustment_policy", "other-basis"), ("instrument_type", "INDEX")])
def test_model_manifest_reconciles_retained_stock_facts_with_normalized_series(candidates, name, value):
    manifest = candidates[ModelKind.DECISION_TREE].manifest
    key, record = next(iter(manifest.lineage.entries.items()))
    changed = replace(record, identity=replace(record.identity, **{name: value}))
    with pytest.raises(ContractError) as error:
        replace(manifest, lineage=SourceLineageCatalog({**manifest.lineage.entries, key: changed}))
    assert error.value.code == "MODEL_SERIES_LINEAGE_MISMATCH"


@pytest.mark.parametrize("mode", ["empty", "missing_key"])
def test_prediction_catalog_cannot_omit_output_keys(source, candidates, mode):
    batch = candidates[ModelKind.DECISION_TREE].predict(source[1])
    entries = dict(batch.lineage.entries)
    if mode == "empty":
        entries.clear()
    else:
        del entries[batch.rows[0].key]
    with pytest.raises(ContractError) as error:
        replace(batch, lineage=SourceLineageCatalog(entries))
    assert error.value.code == "MODEL_LINEAGE_BINDING_MISMATCH"


def _direct_meta_manifest(manifest):
    """Generated metadata exercises public constructors, without claiming OOF fit."""
    return MetaManifest("synthetic-direct-meta", "0" * 64, manifest.train_digest,
                        manifest.schema_digest, manifest.feature_version, manifest.panel_digest,
                        manifest.dataset_id, manifest.config, manifest.train_keys,
                        manifest.trained_through, manifest.target_end_session,
                        manifest.series_identities, manifest.dependency_versions, lineage=manifest.lineage)


def test_meta_manifest_rejects_catalog_missing_its_training_keys(candidates):
    manifest = _direct_meta_manifest(candidates[ModelKind.DECISION_TREE].manifest)
    entries = dict(manifest.lineage.entries)
    del entries[manifest.train_keys[0]]
    with pytest.raises(ContractError) as error:
        replace(manifest, lineage=SourceLineageCatalog(entries))
    assert error.value.code == "MODEL_LINEAGE_BINDING_MISMATCH"


@pytest.mark.parametrize("mode,code", [("unknown", "MODEL_SERIES_LINEAGE_MISMATCH"),
                                        ("missing_key", "MODEL_LINEAGE_BINDING_MISMATCH")])
def test_meta_prediction_constructor_retains_source_identity_and_output_key_bindings(source, candidates, mode, code):
    base = candidates[ModelKind.DECISION_TREE].predict(source[1])
    entries = dict(base.lineage.entries)
    if mode == "unknown":
        entries = {key: None for key in entries}
    else:
        del entries[base.rows[0].key]
    with pytest.raises(ContractError) as error:
        MetaPredictionBatch(_direct_meta_manifest(base.manifest), base.partition_digest, base.role, base.rows,
                            (base.manifest.content_digest,) * 4, (base.content_digest,) * 4,
                            lineage=SourceLineageCatalog(entries))
    assert error.value.code == code


@pytest.mark.parametrize("changes", [{"vintage_id": "another-vintage"}, {"mapping_version": "another-map"},
    {"service_id": "another-service"}, {"price_scale": Decimal("1000")}, {"source_resolution": "D"}])
def test_full_source_identity_changes_fail_even_when_legacy_four_fields_match(source, candidates, changes):
    changed = with_lineage(source[1], **changes)
    assert dict(changed.series_identities) == dict(source[1].series_identities)
    with pytest.raises(ContractError) as error:
        candidates[ModelKind.DECISION_TREE].predict(changed)
    assert error.value.code == "MODEL_SERIES_LINEAGE_MISMATCH"


def test_registry_rejects_report_with_another_training_lineage(source, candidates):
    candidate = candidates[ModelKind.DECISION_TREE]
    report = evaluate_prediction_batch(candidate.predict(source[1]))
    wrong = replace(report, training_lineage=source[1].lineage)
    registry = CandidateRegistry()
    with pytest.raises(ContractError) as error:
        registry.register(candidate, wrong, registration_id="wrong-lineage",
                          registered_at=candidate.manifest.trained_through + timedelta(days=1))
    assert error.value.code == "INVALID_CANDIDATE_REGISTRATION"
    assert registry.list_candidates() == ()


def test_oof_meta_and_final_bases_bind_the_exact_train_and_heldout_lineage(source, candidates):
    train, validation = source
    config = TrainingConfig(forest_estimators=4)
    oof = generate_daily_oof(train, configuration(train), run_id="synthetic-lineage-oof", training_config=config)
    for fold in oof.folds:
        assert fold.heldout_lineage is not None
        for manifest in fold.manifests:
            assert manifest.lineage is not None
            assert manifest.lineage.content_digest != fold.heldout_lineage.content_digest
    wrong_fold = replace(oof.folds[0], heldout_lineage=train.lineage)
    with pytest.raises(ContractError) as error:
        replace(oof, folds=(wrong_fold, *oof.folds[1:]))
    assert error.value.code == "OOF_FOLD_BINDING_MISMATCH"
    meta = fit_meta_candidate(oof, run_id="synthetic-lineage-meta")
    assert meta.manifest.lineage.content_digest == train.lineage.content_digest
    batches = {kind: candidate.predict(validation) for kind, candidate in candidates.items()}
    result = meta.predict(batches)
    report = evaluate_meta_prediction_batch(result)
    assert result.lineage.content_digest == validation.lineage.content_digest
    assert report.training_lineage.content_digest == train.lineage.content_digest
    assert report.evaluation_lineage.content_digest == validation.lineage.content_digest


def test_public_catalog_summary_is_bounded_and_does_not_export_raw_records(source, candidates):
    candidate = candidates[ModelKind.DECISION_TREE]
    registry = CandidateRegistry()
    registry.register(candidate, evaluate_prediction_batch(candidate.predict(source[1])),
                      registration_id="lineage-candidate", registered_at=candidate.manifest.trained_through + timedelta(days=1))
    services = ApplicationServices(load_config(Path(__file__).parents[2] / "configs"), registry)
    item = services.model_registry()["items"][0]
    assert set(item["training_lineage"]) == {"schema_version", "content_digest", "completeness", "record_count",
                                            "missing_record_count", "source_count", "source_catalog_digest"}
    assert item["training_lineage"]["completeness"] == "COMPLETE"
    assert "entries" not in item["training_lineage"] and "source_catalog" not in item["training_lineage"]
    response = run_async(MCPToolDispatcher(services).call("model_registry"))
    assert response["status"] == "success" and response["data"]["items"][0] == item
    assert services.project_status()["runtime_gate"] == "BLOCKED"


@pytest.mark.parametrize("name", ["dataset_ref", "snapshot_ref", "lineage_ref"])
def test_request_references_are_echoed_unverified_and_never_resolved(name):
    class Forbidden:
        def __getattribute__(self, name):
            raise AssertionError("Blocked serving must not touch external dependencies")
    command = DailyPredictionRequest("VIC", "asm_daily_decision_tree", "1.0.0", "lineage-request",
                                     source_clock(), **{name: "synthetic-requested-ref"})
    result = DailyPredictionService(Forbidden(), Forbidden()).predict(command)
    assert result.lineage_verification == "UNVERIFIED" and result.executed_lineage_ref is None
    services = ApplicationServices(load_config(Path(__file__).parents[2] / "configs"))
    response = run_async(MCPToolDispatcher(services).call("predict_daily", payload(**{name: "synthetic-requested-ref"})))
    assert response["status"] == "blocked"
    assert response["data"][name] == "synthetic-requested-ref"
    assert response["data"]["lineage_verification"] == "UNVERIFIED"
    assert response["data"]["executed_lineage_ref"] is response["data"]["input_snapshot_id"] is None


def source_clock():
    from datetime import datetime, timezone
    return datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize("value", ["../dataset", "C:/snapshot", "https://example.invalid", "ref.with.dot", "x" * 129, True])
def test_request_lineage_refs_reject_paths_and_unbounded_values(value):
    services = ApplicationServices(load_config(Path(__file__).parents[2] / "configs"))
    with pytest.raises(ContractError):
        services.predict_daily(payload(lineage_ref=value))
    result = run_async(MCPToolDispatcher(services).call("predict_daily", payload(lineage_ref=value)))
    assert result["error"]["code"] == "INVALID_TOOL_ARGUMENTS"
    assert services.prediction_history()["total"] == 0
