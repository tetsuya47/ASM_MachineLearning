"""Append-only, in-memory snapshots for explicitly supplied synthetic features.

No provider, filesystem, model loading, training or live clock is used. Daily
identity matches OfflineDailyInference; Intraday retains its existing schema.
Freshness is assessed at the supplied decision, never at an invented clock.
"""

from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from re import fullmatch
from threading import RLock
from types import SimpleNamespace

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import InstrumentType
from asm_ml.data.lineage import SourceLineageCatalog, checked_source_lineage
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.features.context import utc_cutoff
from asm_ml.features.daily import FeatureSet
from asm_ml.forecasting.datasets import feature_schema_digest
from asm_ml.intraday.contracts import IntradayHorizon
from asm_ml.intraday.features import IntradayFeatureSet
from asm_ml.intraday.schema import _utc
from .offline_daily import DailyInferenceRequest, _checked_features, _row_catalog, _validate_clocks


def _error(code, message):
    raise ContractError(code, message)


def _daily_features(features):
    """Reuse Daily validation and detach every retained lineage object."""
    checked = _checked_features(features)
    entries = {}
    for row in checked.rows:
        scopes = ((row.symbol, row.source_sessions, row.source_lineages),) + tuple(
            (item.symbol, item.source_sessions, item.source_lineages) for item in row.context_dependencies)
        for symbol, days, lineages in scopes:
            for day, lineage in zip(days, lineages):
                key = symbol, day
                if key in entries and entries[key] != lineage:
                    _error("SNAPSHOT_LINEAGE_CONFLICT", "Snapshot dependencies cannot bind conflicting source evidence.")
                entries[key] = lineage
    # Validate and detach unique records once. Every prefix retains the exact
    # same checked objects, rather than rebuilding its full historical catalog.
    catalog = checked_source_lineage(SourceLineageCatalog(entries))
    rows = []
    for row in checked.rows:
        dependencies = tuple(replace(
            item, source_lineages=tuple(catalog.entries[item.symbol, day] for day in item.source_sessions)
        ) for item in row.context_dependencies)
        rows.append(replace(row, context_dependencies=dependencies, source_lineages=tuple(
            catalog.entries[row.symbol, day] for day in row.source_sessions)))
    copied = replace(checked, rows=tuple(rows))
    if copied.content_digest != features.content_digest:
        _error("SNAPSHOT_BINDING_CHANGED", "Daily features changed during snapshot reconstruction.")
    return copied


def _intraday_features(features):
    if type(features) is not IntradayFeatureSet:
        _error("INVALID_OFFLINE_SNAPSHOT", "An exact Intraday feature set is required.")
    # Existing constructors deeply revalidate raw, normalized, lineage, session
    # and dependency contracts. Compare row and parent digests before admission.
    try:
        rows = tuple(replace(row) for row in features.rows)
        if any(before.content_digest != after.content_digest for before, after in zip(features.rows, rows)):
            _error("SNAPSHOT_BINDING_CHANGED", "Intraday row content no longer matches its stored digest.")
        checked = replace(features, rows=rows)
        if checked.content_digest != features.content_digest:
            _error("SNAPSHOT_BINDING_CHANGED", "Intraday features no longer match their stored digest.")
        return checked
    except ContractError:
        raise
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        _error("INVALID_OFFLINE_SNAPSHOT", "Malformed Intraday features cannot enter a snapshot.")


@dataclass(frozen=True, slots=True)
class OfflineSnapshot:
    """Bound input and caller policy; neither readiness nor model acceptance.

    snapshot_id identifies the model input. content_digest also pins the
    freshness policy and manager schema; the Daily input ID intentionally keeps
    its established inference formula. None values and missing reasons survive.
    """

    symbol: str
    horizon: str
    prediction_as_of: datetime
    feature_version: str
    schema_digest: str
    features: FeatureSet | IntradayFeatureSet
    trading_date: date | None
    event_time: datetime | None
    max_feature_age: timedelta
    intraday_horizon: IntradayHorizon | None = None
    schema_version: str = "offline-snapshot-v1"
    snapshot_id: str = field(init=False)
    content_digest: str = field(init=False)
    evidence_class: EvidenceClass = field(default=EvidenceClass.SYNTHETIC, init=False)
    data_readiness: str = field(default="NOT_READY", init=False)
    production_readiness: str = field(default="BLOCKED", init=False)
    real_readiness_eligible: bool = field(default=False, init=False)

    def __post_init__(self):
        try:
            self._validate()
        except ContractError:
            raise
        except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
            _error("INVALID_OFFLINE_SNAPSHOT", "Snapshot inputs must retain their exact typed causal bindings.")

    def _validate(self):
        if (self.schema_version != "offline-snapshot-v1" or type(self.symbol) is not str
                or type(self.max_feature_age) is not timedelta
                or not timedelta(0) < self.max_feature_age <= timedelta(days=31)):
            _error("INVALID_OFFLINE_SNAPSHOT", "An explicit bounded snapshot identity and freshness policy are required.")
        if self.horizon == "1d":
            if type(self.trading_date) is not date or self.event_time is not None or self.intraday_horizon is not None:
                _error("SNAPSHOT_HORIZON_MISMATCH", "Daily snapshots require only an explicit Daily session.")
            cutoff = utc_cutoff(self.prediction_as_of, self.trading_date)
            features = _daily_features(self.features)
            row = features.by_key.get((self.symbol, self.trading_date))
            if row is None or row.instrument_type is not InstrumentType.STOCK:
                _error("SNAPSHOT_INPUT_MISSING", "The requested stock/session is absent from the supplied Daily features.")
            catalog = _row_catalog(row)
            _validate_clocks(row, catalog, SimpleNamespace(
                prediction_as_of=cutoff, max_feature_age=self.max_feature_age))
            schema = feature_schema_digest(features.names, features.config, features.feature_version)
            snapshot_id = canonical_digest({"feature_set": features.content_digest, "row": row,
                                            "lineage": catalog.content_digest, "as_of": cutoff})
        else:
            if type(self.intraday_horizon) is not IntradayHorizon or self.trading_date is not None:
                _error("SNAPSHOT_HORIZON_MISMATCH", "Intraday snapshots require their exact separate horizon contract.")
            horizon = replace(self.intraday_horizon)
            if self.horizon != horizon.horizon:
                _error("SNAPSHOT_HORIZON_MISMATCH", "The Intraday route must match its namespaced horizon exactly.")
            cutoff = _utc(self.prediction_as_of, "prediction_as_of")
            event_time = _utc(self.event_time, "event_time")
            features = _intraday_features(self.features)
            if features.interval is not horizon.interval or features.feature_version != horizon.feature_version:
                _error("SNAPSHOT_HORIZON_MISMATCH", "Intraday interval and feature version must match their horizon.")
            row = features.by_key.get((self.symbol, horizon.interval, event_time))
            if row is None:
                _error("SNAPSHOT_INPUT_MISSING", "The requested stock/candle is absent from the supplied Intraday features.")
            if row.decision_at != cutoff:
                _error("SNAPSHOT_CUTOFF_MISMATCH", "Intraday features must use the exact requested decision cutoff.")
            candle = row.current.candle
            sources = (row.current,) + row.dependencies
            if any(source.candle.available_at is None or any(instant > cutoff for instant in (
                    source.candle.end, source.candle.retrieved_at, source.candle.available_at))
                   for source in sources):
                _error("SNAPSHOT_FUTURE_INPUT", "Every Intraday source must be closed, retrieved and available at the cutoff.")
            if (cutoff - candle.end > self.max_feature_age
                    or cutoff - candle.available_at > self.max_feature_age):
                _error("SNAPSHOT_STALE_INPUT", "The selected Intraday candle exceeds the supplied event or availability age.")
            schema = canonical_digest({"feature_version": features.feature_version,
                                       "names": features.names, "config": features.config})
            snapshot_id = canonical_digest({"feature_set": features.content_digest,
                                            "row": row.content_digest, "horizon": horizon,
                                            "as_of": cutoff, "schema_digest": schema})
            object.__setattr__(self, "event_time", event_time)
            object.__setattr__(self, "intraday_horizon", horizon)
        if self.feature_version != features.feature_version or self.schema_digest != schema:
            _error("SNAPSHOT_SCHEMA_MISMATCH", "Snapshot versions and schema must bind the supplied feature configuration.")
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "prediction_as_of", cutoff)
        object.__setattr__(self, "snapshot_id", snapshot_id)
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "snapshot_id": snapshot_id,
            "symbol": self.symbol, "horizon": self.horizon, "as_of": cutoff,
            "feature_version": self.feature_version, "schema_digest": schema,
            "trading_date": self.trading_date, "event_time": self.event_time,
            "max_feature_age_us": self.max_feature_age // timedelta(microseconds=1),
        }))


def _checked_snapshot(snapshot):
    if type(snapshot) is not OfflineSnapshot:
        _error("INVALID_OFFLINE_SNAPSHOT", "An exact offline snapshot is required.")
    checked = replace(snapshot)
    if checked.snapshot_id != snapshot.snapshot_id or checked.content_digest != snapshot.content_digest:
        _error("SNAPSHOT_BINDING_CHANGED", "The retained snapshot no longer matches its recorded identity.")
    return checked


class OfflineSnapshotManager:
    """Thread-safe bounded immutable records, local to this process.

    Intraday's existing feature contract has no evidence-class field; accepting
    it is a caller assertion of synthetic origin, not authentication of origin.
    No manager method discovers or obtains data or opens readiness gates.
    """

    def __init__(self, *, max_snapshots=1000):
        if type(max_snapshots) is not int or not 1 <= max_snapshots <= 10_000:
            _error("INVALID_SNAPSHOT_CAPACITY", "Snapshot capacity must be a plain integer from one to 10000.")
        self._capacity, self._snapshots, self._lock = max_snapshots, {}, RLock()

    def _capture(self, snapshot):
        # Public capture methods have just constructed this validated instance;
        # it has not been exposed to caller mutation. Return a separate checked
        # copy and recheck retained records on every subsequent lookup.
        checked = snapshot
        with self._lock:
            previous = self._snapshots.get(checked.snapshot_id)
            if previous is not None:
                previous = _checked_snapshot(previous)
                if previous.content_digest != checked.content_digest:
                    _error("SNAPSHOT_IDENTITY_COLLISION", "A snapshot input identity cannot overwrite a different recorded policy.")
            else:
                if len(self._snapshots) >= self._capacity:
                    _error("SNAPSHOT_CAPACITY_EXCEEDED", "The bounded snapshot manager is full; existing records are never evicted.")
                self._snapshots[checked.snapshot_id] = checked
            return _checked_snapshot(checked)

    def capture_daily(self, features, request):
        if type(request) is not DailyInferenceRequest:
            _error("INVALID_INFERENCE_REQUEST", "A typed Daily inference request is required for snapshot capture.")
        request, features = replace(request), _daily_features(features)
        return self._capture(OfflineSnapshot(
            request.symbol, "1d", request.prediction_as_of, features.feature_version,
            feature_schema_digest(features.names, features.config, features.feature_version),
            features, request.trading_date, None, request.max_feature_age))

    def capture_intraday(self, features, horizon, symbol, event_time, prediction_as_of, max_feature_age,
                         *, evidence_class):
        if evidence_class is not EvidenceClass.SYNTHETIC:
            _error("REAL_DATA_EXECUTION_BLOCKED", "Intraday capture requires an explicit synthetic evidence declaration.")
        if type(horizon) is not IntradayHorizon:
            _error("SNAPSHOT_HORIZON_MISMATCH", "An exact Intraday horizon is required.")
        features, horizon = _intraday_features(features), replace(horizon)
        schema = canonical_digest({"feature_version": features.feature_version,
                                   "names": features.names, "config": features.config})
        return self._capture(OfflineSnapshot(
            symbol, horizon.horizon, prediction_as_of, features.feature_version, schema,
            features, None, event_time, max_feature_age, horizon))

    def get(self, snapshot_id):
        if type(snapshot_id) is not str or fullmatch(r"[a-f0-9]{64}", snapshot_id) is None:
            _error("INVALID_SNAPSHOT_ID", "A content-addressed snapshot ID is required.")
        with self._lock:
            snapshot = self._snapshots.get(snapshot_id)
            if snapshot is None:
                _error("SNAPSHOT_MISSING", "The explicitly requested snapshot is absent.")
            checked = _checked_snapshot(snapshot)
            if checked.snapshot_id != snapshot_id:
                _error("SNAPSHOT_BINDING_CHANGED", "Stored snapshot identity no longer matches its lookup key.")
            return checked


__all__ = ["OfflineSnapshot", "OfflineSnapshotManager"]
