"""Unlabeled Daily inference from explicitly selected offline model artifacts.

No provider, training, acceptance, production resolver or fallback is called.
The complete supplied FeatureSet retains causal prefix validation; only the
requested stock/session is predicted. Missing values are rejected explicitly.
"""

from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from math import isfinite
from re import fullmatch

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import InstrumentType
from asm_ml.data.lineage import SourceLineageCatalog, checked_source_lineage
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.data.validation.strict_daily import _APPROVED_INDICES, _APPROVED_STOCKS
from asm_ml.features.context import ContextDependency, ContextStatus, MarketContextConfig, utc_cutoff
from asm_ml.features.daily import FeatureConfig, FeatureRow, FeatureSet
from asm_ml.forecasting.datasets import feature_schema_digest
from asm_ml.forecasting.training import _compatible_lineage, training_validation_scope
from asm_ml.registry.artifacts import ArtifactReference, OfflineDailyArtifactStore


def _error(code, message):
    raise ContractError(code, message)


@dataclass(frozen=True, slots=True)
class DailyInferenceRequest:
    reference: ArtifactReference
    symbol: str
    trading_date: date
    prediction_as_of: datetime
    max_feature_age: timedelta
    request_id: str

    def __post_init__(self):
        if (type(self.reference) is not ArtifactReference or type(self.symbol) is not str
                or self.symbol not in _APPROVED_STOCKS
                or type(self.trading_date) is not date or type(self.max_feature_age) is not timedelta
                or not timedelta(0) < self.max_feature_age <= timedelta(days=31)
                or type(self.request_id) is not str
                or fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", self.request_id) is None):
            _error("INVALID_INFERENCE_REQUEST", "An explicit stock, artifact, Daily session, bounded freshness policy and request ID are required.")
        object.__setattr__(self, "reference", replace(self.reference))
        # Reuse the established Vietnam session-date and aware-clock convention.
        object.__setattr__(self, "prediction_as_of", utc_cutoff(self.prediction_as_of, self.trading_date))


@dataclass(frozen=True, slots=True)
class DailyInferenceResult:
    model_id: str
    model_version: str
    artifact_id: str
    artifact_manifest_sha256: str
    symbol: str
    trading_date: date
    prediction_as_of: datetime
    probability_up: float
    prediction: int
    feature_version: str
    schema_digest: str
    input_snapshot_id: str
    input_dataset_id: str
    input_panel_digest: str
    input_provenance: SourceLineageCatalog
    source_record_ids: tuple[str, ...]
    request_id: str
    trained_through: datetime
    status: str = field(default="predicted_offline", init=False)
    horizon: str = field(default="1d", init=False)
    real_readiness_eligible: bool = field(default=False, init=False)
    production_readiness: str = field(default="BLOCKED", init=False)
    evidence_class: EvidenceClass = field(default=EvidenceClass.SYNTHETIC, init=False)
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (type(self.probability_up) is not float or not isfinite(self.probability_up)
                or not 0 <= self.probability_up <= 1 or type(self.prediction) is not int
                or self.prediction != int(self.probability_up >= 0.5)
                or type(self.input_provenance) is not SourceLineageCatalog):
            _error("INVALID_MODEL_OUTPUT", "Offline Daily output requires finite binary probabilities and traceable input lineage.")
        object.__setattr__(self, "input_provenance", checked_source_lineage(self.input_provenance))
        object.__setattr__(self, "content_digest", canonical_digest({
            name: getattr(self, name) for name in self.__dataclass_fields__ if name != "content_digest"
        }))


def _checked_features(features):
    if type(features) is not FeatureSet or features.evidence_class is not EvidenceClass.SYNTHETIC:
        _error("REAL_DATA_EXECUTION_BLOCKED", "Offline Daily inference requires an explicit synthetic FeatureSet.")
    if features.horizon != "1d" or type(features.config) is not FeatureConfig:
        _error("MODEL_FEATURE_VERSION_MISMATCH", "Only the existing versioned Daily feature contract is supported.")
    try:
        context = features.config.market_context
        if context is not None:
            if type(context) is not MarketContextConfig:
                raise ValueError
            context = replace(context)
        config = replace(features.config, market_context=context)
        rows = []
        for row in features.rows:
            if type(row) is not FeatureRow:
                raise ValueError
            provenance = []
            for source in row.source_provenance:
                if type(source) is not ProviderProvenance:
                    raise ValueError
                provenance.append(replace(source))
            dependencies = []
            for dependency in row.context_dependencies:
                if type(dependency) is not ContextDependency:
                    raise ValueError
                dependencies.append(replace(dependency, source_provenance=tuple(
                    replace(item) for item in dependency.source_provenance)))
            checked_row = replace(row, source_provenance=tuple(provenance),
                                  context_dependencies=tuple(dependencies))
            if context is not None and checked_row.instrument_type is InstrumentType.STOCK:
                if (tuple(item.symbol for item in dependencies) != _APPROVED_INDICES
                        or any(item.feature_names != context.feature_names for item in dependencies)
                        or checked_row.values[-len(_APPROVED_INDICES) * len(context.feature_names):]
                        != tuple(value for item in dependencies for value in item.values)):
                    _error("INFERENCE_CONTEXT_BINDING_MISMATCH", "Context columns must bind their exact ordered index dependencies.")
            rows.append(checked_row)
        checked = replace(features, config=config, rows=tuple(rows))
        if checked.content_digest != features.content_digest:
            _error("INFERENCE_INPUT_BINDING_MISMATCH", "Feature inputs no longer match their recorded causal snapshot.")
        return checked
    except ContractError:
        raise
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        _error("INVALID_INFERENCE_INPUT", "Malformed Daily features cannot be used for prediction.")


def _row_catalog(row):
    entries = {}

    def add(symbol, days, lineages):
        for day, lineage in zip(days, lineages):
            key = symbol, day
            if key in entries and entries[key] != lineage:
                _error("INFERENCE_LINEAGE_MISMATCH", "Input dependencies contain conflicting source lineage.")
            entries[key] = lineage

    add(row.symbol, row.source_sessions, row.source_lineages)
    for dependency in row.context_dependencies:
        add(dependency.symbol, dependency.source_sessions, dependency.source_lineages)
    return checked_source_lineage(SourceLineageCatalog(entries))


def _validate_clocks(row, catalog, request):
    cutoff = request.prediction_as_of
    if (row.available_at is None or row.latest_retrieved_at is None
            or any(source.available_at is None for source in row.source_provenance)):
        _error("INFERENCE_AVAILABILITY_UNKNOWN", "Every selected feature dependency needs explicit availability and retrieval clocks.")
    clocks = [row.available_at, row.latest_retrieved_at]
    if row.prediction_as_of is not None and row.prediction_as_of != cutoff:
        _error("INVALID_CONTEXT_CUTOFF", "Joined features must use the exact requested decision cutoff.")
    for dependency in row.context_dependencies:
        if dependency.status is not ContextStatus.READY:
            _error("INFERENCE_CONTEXT_UNAVAILABLE", "All declared market context must be observed and available for offline inference.")
        clocks.extend((dependency.available_at, dependency.latest_retrieved_at))
    for lineage in catalog.entries.values():
        if lineage is None:
            continue  # Explicit unknown lineage remains UNKNOWN, never fabricated.
        clocks.extend(instant for instant in (lineage.event_time, lineage.finalized_at) if instant is not None)
        if lineage.provenance is not None:
            if lineage.provenance.available_at is None:
                _error("INFERENCE_AVAILABILITY_UNKNOWN", "Declared lineage cannot hide unknown source availability.")
            clocks.extend((lineage.provenance.available_at, lineage.provenance.retrieved_at))
    if any(instant is None or instant > cutoff for instant in clocks):
        _error("INFERENCE_FUTURE_INPUT", "All input dependency clocks must be known by prediction_as_of.")
    # Old prefix observations are legitimate indicator dependencies. Freshness
    # concerns the selected current stock/index observations, using availability
    # and never a recent retrieval as a substitute for old availability.
    latest_sources = (row.source_provenance[-1],) + tuple(
        dependency.source_provenance[-1] for dependency in row.context_dependencies)
    if any(cutoff - source.available_at > request.max_feature_age for source in latest_sources):
        _error("INFERENCE_STALE_INPUT", "The selected current observation exceeds the caller's explicit freshness limit.")


class OfflineDailyInference:
    def __init__(self, store):
        if type(store) is not OfflineDailyArtifactStore:
            _error("INVALID_INFERENCE_STORE", "Offline inference requires the controlled Daily artifact store.")
        self._store = store

    @training_validation_scope
    def predict(self, features, request):
        if type(request) is not DailyInferenceRequest:
            _error("INVALID_INFERENCE_REQUEST", "A typed explicit Daily inference request is required.")
        request = replace(request)
        features = _checked_features(features)
        schema = feature_schema_digest(features.names, features.config, features.feature_version)
        artifact = self._store.load(request.reference, expected_schema_digest=schema,
                                    expected_feature_version=features.feature_version)
        manifest = artifact.manifest
        if features.names != artifact.feature_names:
            _error("MODEL_FEATURE_VERSION_MISMATCH", "Input features must retain the exact fitted column order.")
        row = features.by_key.get((request.symbol, request.trading_date))
        if row is None or row.instrument_type is not InstrumentType.STOCK:
            _error("INFERENCE_INPUT_MISSING", "The requested stock/session is absent from the supplied feature snapshot.")
        if any(value is None for value in row.values):
            _error("INFERENCE_MISSING_FEATURES", "Missing feature values are rejected; no implicit inference imputation is permitted.")
        if (request.symbol not in manifest.series_identities
                or any(source.provider_id != manifest.series_identities[request.symbol][0]
                       for source in row.source_provenance)):
            _error("MODEL_SERIES_MISMATCH", "Input source identity must match the trained stock series.")
        # Legacy missing lineage does not erase the original inspected provider
        # identities retained in the training context dependencies.
        trained_context_sources = {}
        for sample in manifest.training_evidence.source_partition.samples:
            for dependency in sample.context_dependencies:
                trained_context_sources.setdefault(dependency.symbol, set()).update(
                    source.provider_id for source in dependency.source_provenance)
        for dependency in row.context_dependencies:
            if (not trained_context_sources.get(dependency.symbol)
                    or {source.provider_id for source in dependency.source_provenance}
                    != trained_context_sources[dependency.symbol]):
                _error("MODEL_SERIES_MISMATCH", "Index context must retain the source provider identity observed during training.")
        catalog = _row_catalog(row)
        _compatible_lineage(manifest.lineage, catalog if manifest.lineage is not None else None)
        if manifest.lineage is None and any(item is not None for item in catalog.entries.values()):
            _error("MODEL_LINEAGE_BINDING_MISMATCH", "Inference cannot add source lineage absent from the training contract.")
        _validate_clocks(row, catalog, request)
        if (row.key in set(manifest.train_keys) or row.trading_date <= manifest.target_end_session
                or request.prediction_as_of <= manifest.trained_through
                or request.prediction_as_of < artifact.metadata.training_recorded_at
                or request.prediction_as_of < artifact.created_at):
            _error("IN_SAMPLE_PREDICTION_FORBIDDEN", "Offline prediction must follow the model's training outcomes, recorded fit and artifact creation.")
        try:
            import numpy as np

            probabilities = artifact._pipeline.predict_proba(np.asarray([row.values], dtype=float))
            if (tuple(artifact._pipeline.classes_) != (0, 1) or probabilities.shape != (1, 2)
                    or not np.isfinite(probabilities).all() or (probabilities < 0).any()
                    or (probabilities > 1).any()
                    or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)):
                _error("INVALID_MODEL_OUTPUT", "The artifact did not produce normalized ordered binary probabilities.")
            probability = float(probabilities[0, 1])
        except ContractError:
            raise
        except (AttributeError, ValueError, TypeError, OverflowError, FloatingPointError, RuntimeError):
            _error("MODEL_PREDICTION_FAILED", "The explicitly requested artifact could not predict the supplied features.")
        records = row.source_record_ids + tuple(
            item for dependency in row.context_dependencies for item in dependency.source_record_ids)
        snapshot = canonical_digest({"feature_set": features.content_digest, "row": row,
                                     "lineage": catalog.content_digest, "as_of": request.prediction_as_of})
        return DailyInferenceResult(
            manifest.model_id, manifest.model_version, request.reference.artifact_id,
            request.reference.manifest_sha256, row.symbol, row.trading_date,
            request.prediction_as_of.astimezone(timezone.utc), probability, int(probability >= 0.5),
            manifest.feature_version, schema, snapshot, features.dataset_id, features.panel_digest,
            catalog, records, request.request_id, manifest.trained_through,
        )


__all__ = ["DailyInferenceRequest", "DailyInferenceResult", "OfflineDailyInference"]
