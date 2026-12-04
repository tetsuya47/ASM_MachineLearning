"""Purged chronological Daily datasets over explicit in-memory software inputs.

Split dates group all stock symbols globally. Date boundaries are chosen before
warm-up filtering; explicit knowledge instants are never guessed from a date.
Normalized inputs, partitions and declared origin do not approve market data.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from enum import Enum
from math import floor, isclose, isfinite
from types import MappingProxyType

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.lineage import RecordLineage, SourceLineageCatalog
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.data.validation.strict_daily import _APPROVED_STOCKS
from asm_ml.data.validation.strict_daily import _APPROVED_INDICES
from asm_ml.features import FeatureConfig, FeatureSet, build_daily_features
from asm_ml.features.daily import _FEATURE_VERSION, _names, _version
from asm_ml.features.context import ContextDependency, ContextStatus, utc_cutoff
from .labels import generate_daily_labels


class Partition(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


def _aware(value):
    try:
        return isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() is not None
    except (TypeError, ValueError, OverflowError):
        return False


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def feature_schema_digest(names, config, feature_version=None):
    """Bind names and numeric semantics, including settings absent from names."""
    if feature_version is None and isinstance(config, FeatureConfig):
        feature_version = _version(config)
    if (not isinstance(config, FeatureConfig) or feature_version != _version(config)
            or not isinstance(names, (tuple, list)) or tuple(names) != _names(config)):
        raise ContractError("INVALID_DATASET_SCHEMA", "Feature names, configuration and version must agree.")
    return canonical_digest({"schema_version": "1.0.0", "horizon": "1d",
                             "feature_names": tuple(names), "feature_config": config,
                             "feature_version": feature_version})


@dataclass(frozen=True, slots=True)
class TemporalSplitConfig:
    """Exactly one global date-split rule plus two explicit UTC-aware cutoffs.

    cutoff_dates name the first Validation and Test dates and must occur in the
    supplied stock panel. ratios allocate floor(N*train) and floor(N*(train+val))
    unique dates. Unknown clocks are errors by default; drop never creates them.
    """

    boundary_instants: tuple[datetime, datetime]
    ratios: tuple[float, float, float] | None = None
    cutoff_dates: tuple[date, date] | None = None
    warmup_policy: str = "drop"
    unknown_time_policy: str = "error"
    schema_version: str = "1.0.0"

    def __post_init__(self):
        if (self.schema_version != "1.0.0" or not isinstance(self.warmup_policy, str)
                or self.warmup_policy not in {"drop", "retain"}
                or not isinstance(self.unknown_time_policy, str)
                or self.unknown_time_policy not in {"error", "drop"}):
            raise ContractError("INVALID_SPLIT_CONFIG", "Unsupported split version or missing-value policy.")
        instants = self.boundary_instants
        if (not isinstance(instants, (tuple, list)) or len(instants) != 2
                or not all(_aware(value) for value in instants) or instants[0] >= instants[1]):
            raise ContractError("INVALID_SPLIT_CLOCKS", "Two strictly increasing aware boundary instants are required.")
        object.__setattr__(self, "boundary_instants", tuple(value.astimezone(timezone.utc) for value in instants))
        if (self.ratios is None) == (self.cutoff_dates is None):
            raise ContractError("INVALID_SPLIT_CONFIG", "Supply exactly one of ratios or cutoff_dates.")
        if self.ratios is not None:
            values = self.ratios
            try:
                ratios = tuple(float(value) for value in values) if (
                    isinstance(values, (tuple, list)) and len(values) == 3
                    and all(type(value) in (int, float) for value in values)) else ()
                valid = (len(ratios) == 3 and all(isfinite(value) and 0 < value < 1 for value in ratios)
                         and isclose(sum(ratios), 1.0, rel_tol=0, abs_tol=1e-12))
            except (TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                raise ContractError("INVALID_SPLIT_RATIOS", "Three finite positive ratios summing to one are required.")
            object.__setattr__(self, "ratios", ratios)
        else:
            dates = self.cutoff_dates
            if (not isinstance(dates, (tuple, list)) or len(dates) != 2
                    or any(type(value) is not date for value in dates) or dates[0] >= dates[1]):
                raise ContractError("INVALID_SPLIT_DATES", "Two strictly increasing first-held-out dates are required.")
            object.__setattr__(self, "cutoff_dates", tuple(dates))


@dataclass(frozen=True, slots=True)
class Sample:
    """A forecast input whose decision strictly precedes outcome availability."""

    symbol: str
    trading_date: date
    values: tuple[float | None, ...]
    target: int
    target_end_session: date
    target_available_at: datetime
    feature_available_at: datetime
    feature_latest_retrieved_at: datetime
    latest_retrieved_at: datetime
    input_end_session: date
    source_sessions: tuple[date, ...]
    source_record_ids: tuple[str, ...]
    feature_provenance: tuple[ProviderProvenance, ...]
    current_provenance: ProviderProvenance
    successor_provenance: ProviderProvenance
    origin_partition: Partition
    feature_lineages: tuple[RecordLineage | None, ...] | None = None
    current_lineage: RecordLineage | None = None
    successor_lineage: RecordLineage | None = None
    context_dependencies: tuple[ContextDependency, ...] = ()
    prediction_as_of: datetime | None = None

    def __post_init__(self):
        if (self.symbol not in _APPROVED_STOCKS or type(self.trading_date) is not date
                or self.input_end_session != self.trading_date or type(self.target_end_session) is not date
                or self.target_end_session <= self.trading_date
                or type(self.target) is not int or self.target not in (0, 1)
                or not isinstance(self.origin_partition, Partition)):
            raise ContractError("INVALID_DATASET_SAMPLE", "A stock key, future outcome session and binary target are required.")
        for name in ("values", "source_sessions", "source_record_ids", "feature_provenance"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)) or not values:
                raise ContractError("INVALID_DATASET_SAMPLE", "Feature values and explicit lineage sequences are required.", field=name)
            object.__setattr__(self, name, tuple(values))
        if any(value is not None and (type(value) is not float or not isfinite(value)) for value in self.values):
            raise ContractError("INVALID_DATASET_NUMBER", "Feature values must be finite floats or explicit None.")
        provenance = self.feature_provenance
        lineages = (None,) * len(provenance) if self.feature_lineages is None else self.feature_lineages
        if (not isinstance(lineages, (tuple, list)) or len(lineages) != len(provenance)
                or any(item is not None and not isinstance(item, RecordLineage) for item in lineages)):
            raise ContractError("INVALID_DATASET_LINEAGE", "Feature lineage references must align with their source prefix.")
        object.__setattr__(self, "feature_lineages", tuple(lineages))
        if self.current_lineage != lineages[-1]:
            raise ContractError("INVALID_DATASET_LINEAGE", "Current lineage must match the final feature dependency.")
        for lineage, session, source in (*zip(lineages, self.source_sessions, provenance),
                                          (self.successor_lineage, self.target_end_session, self.successor_provenance)):
            if lineage is not None and (not isinstance(lineage, RecordLineage)
                    or lineage.identity.symbol != self.symbol or lineage.trading_date != session
                    or lineage.provenance != source):
                raise ContractError("INVALID_DATASET_LINEAGE", "Sample lineage must bind its actual dependency keys and provenance.")
        if (any(not isinstance(item, ProviderProvenance) for item in provenance)
                or not isinstance(self.current_provenance, ProviderProvenance)
                or not isinstance(self.successor_provenance, ProviderProvenance)
                or provenance[-1] != self.current_provenance
                or any(item.provider_id != self.current_provenance.provider_id for item in provenance)
                or self.current_provenance.provider_id != self.successor_provenance.provider_id
                or self.source_record_ids != tuple(item.source_record_id for item in provenance) + (self.successor_provenance.source_record_id,)
                or len(self.source_sessions) != len(provenance)
                or any(type(session) is not date for session in self.source_sessions)
                or any(left >= right for left, right in zip(self.source_sessions, self.source_sessions[1:]))
                or self.source_sessions[-1] != self.trading_date):
            raise ContractError("INVALID_DATASET_LINEAGE", "Feature prefix and label successor lineage must reconcile.")
        if (any(item.available_at is None for item in provenance)
                or self.successor_provenance.available_at is None
                or not all(_aware(getattr(self, name)) for name in (
                    "target_available_at", "feature_available_at", "feature_latest_retrieved_at", "latest_retrieved_at"))):
            raise ContractError("UNKNOWN_SAMPLE_KNOWLEDGE", "Retained samples require explicit availability and retrieval instants.")
        if (self.feature_available_at != max(item.available_at for item in provenance)
                or self.target_available_at != max(self.current_provenance.available_at, self.successor_provenance.available_at)
                or self.feature_latest_retrieved_at != max(item.retrieved_at for item in provenance)
                or self.latest_retrieved_at != max(self.feature_latest_retrieved_at, self.successor_provenance.retrieved_at)):
            raise ContractError("INVALID_DATASET_TIMESTAMPS", "Sample timestamps must preserve feature and target source semantics.")
        if not isinstance(self.context_dependencies, (tuple, list)) or any(
                not isinstance(item, ContextDependency) for item in self.context_dependencies):
            raise ContractError("INVALID_DATASET_LINEAGE", "Typed market context dependencies are required.")
        object.__setattr__(self, "context_dependencies", tuple(self.context_dependencies))
        if self.prediction_as_of is not None:
            cutoff = utc_cutoff(self.prediction_as_of, self.trading_date)
            object.__setattr__(self, "prediction_as_of", cutoff)
            if (max(self.feature_available_at, self.feature_latest_retrieved_at) > cutoff
                    or any(item.trading_date != self.trading_date or item.status is ContextStatus.READY
                           and (item.available_at > cutoff or item.latest_retrieved_at > cutoff)
                           for item in self.context_dependencies)):
                raise ContractError("INVALID_CONTEXT_CUTOFF", "Sample dependencies cannot arrive after the decision cutoff.")
        elif self.context_dependencies:
            raise ContractError("INVALID_CONTEXT_CUTOFF", "Market context requires an explicit prediction cutoff.")
        if self.feature_decision_at >= self.target_available_at:
            raise ContractError("FEATURE_DECISION_NOT_BEFORE_OUTCOME", "A forecast decision must precede its outcome's explicit availability.")

    @property
    def key(self):
        return self.symbol, self.trading_date

    @property
    def known_through(self):
        return max(self.feature_decision_at, self.target_available_at, self.latest_retrieved_at)

    @property
    def feature_decision_at(self):
        return (self.prediction_as_of if self.prediction_as_of is not None
                else max(self.feature_available_at, self.feature_latest_retrieved_at))

    @property
    def lineage_entries(self):
        entries = {(self.symbol, day): lineage for day, lineage in zip(self.source_sessions, self.feature_lineages)}
        entries[self.symbol, self.target_end_session] = self.successor_lineage
        for dependency in self.context_dependencies:
            if dependency.status is ContextStatus.READY:
                for day, lineage in zip(dependency.source_sessions, dependency.source_lineages):
                    key = dependency.symbol, day
                    if key in entries and entries[key] != lineage:
                        raise ContractError("INVALID_DATASET_LINEAGE", "Conflicting dependency lineage cannot be combined.")
                    entries[key] = lineage
        return MappingProxyType(entries)


@dataclass(frozen=True, slots=True)
class DatasetPartition:
    role: Partition
    samples: tuple[Sample, ...]
    feature_names: tuple[str, ...]
    feature_config: FeatureConfig
    feature_version: str
    dataset_id: str
    panel_digest: str
    evidence_class: EvidenceClass
    series_identities: Mapping[str, tuple[object, ...]]
    lineage: SourceLineageCatalog | None = None
    schema_digest: str = field(init=False)
    content_digest: str = field(init=False)

    def __post_init__(self):
        schema = feature_schema_digest(self.feature_names, self.feature_config, self.feature_version)
        if (not isinstance(self.role, Partition) or not isinstance(self.samples, (tuple, list))
                or not self.samples or any(not isinstance(sample, Sample) for sample in self.samples)
                or not isinstance(self.dataset_id, str) or not self.dataset_id.strip()
                or not _digest(self.panel_digest) or not isinstance(self.evidence_class, EvidenceClass)):
            raise ContractError("INVALID_DATASET_PARTITION", "A nonempty typed partition and bound dataset identity are required.")
        samples, names = tuple(self.samples), tuple(self.feature_names)
        keys = tuple(sample.key for sample in samples)
        if keys != tuple(sorted(keys)) or len(set(keys)) != len(keys):
            raise ContractError("INVALID_DATASET_ORDER", "Partition sample keys must be unique and canonical.")
        if any(len(sample.values) != len(names) for sample in samples):
            raise ContractError("INVALID_DATASET_SCHEMA", "Sample values must match the exact ordered feature schema.")
        context = self.feature_config.market_context
        for sample in samples:
            if context is None:
                if sample.context_dependencies or sample.prediction_as_of is not None:
                    raise ContractError("INVALID_DATASET_SCHEMA", "Context dependencies require an explicitly joined feature schema.")
            else:
                if (sample.prediction_as_of is None
                        or tuple(item.symbol for item in sample.context_dependencies) != _APPROVED_INDICES
                        or any(item.feature_names != context.feature_names for item in sample.context_dependencies)
                        or sample.values[-len(_APPROVED_INDICES) * len(context.feature_names):]
                        != tuple(value for item in sample.context_dependencies for value in item.values)):
                    raise ContractError("INVALID_DATASET_SCHEMA", "Every context column must bind its exact ordered index dependency.")
        if self.role is Partition.TRAIN and any(sample.origin_partition is not Partition.TRAIN for sample in samples):
            raise ContractError("OUTER_HOLDOUT_TRAINING_FORBIDDEN", "Outer Validation or Test samples cannot become training data.")
        if self.role is Partition.VALIDATION and any(sample.origin_partition is Partition.TEST for sample in samples):
            raise ContractError("OUTER_TEST_VALIDATION_FORBIDDEN", "Outer Test samples cannot become development validation data.")
        if self.role is Partition.TEST and any(sample.origin_partition is not Partition.TEST for sample in samples):
            raise ContractError("INVALID_DATASET_ORIGIN", "The outer Test partition must retain its original membership.")
        if not isinstance(self.series_identities, Mapping):
            raise ContractError("INVALID_DATASET_LINEAGE", "Explicit per-symbol normalized series identities are required.")
        identities = {}
        for symbol, identity in self.series_identities.items():
            if (not isinstance(symbol, str) or symbol not in _APPROVED_STOCKS
                    or not isinstance(identity, (tuple, list)) or len(identity) != 4
                    or any(not isinstance(value, str) or not value.strip() for value in identity)):
                raise ContractError("INVALID_DATASET_LINEAGE", "Stock series identities require provider, exchange, currency and adjustment.")
            identities[symbol] = tuple(identity)
        if any(sample.symbol not in identities or identities[sample.symbol][0] != sample.current_provenance.provider_id for sample in samples):
            raise ContractError("INVALID_DATASET_LINEAGE", "Each sample must retain its normalized source series identity.")
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "series_identities", MappingProxyType(dict(sorted(identities.items()))))
        entries = {}
        for sample in samples:
            for key, lineage in sample.lineage_entries.items():
                if key in entries and entries[key] != lineage:
                    raise ContractError("INVALID_DATASET_LINEAGE", "Partition dependencies must retain one exact lineage per source row.")
                entries[key] = lineage
        catalog = SourceLineageCatalog(entries)
        if self.lineage is not None and self.lineage != catalog:
            raise ContractError("INVALID_DATASET_LINEAGE", "Partition lineage must equal the actual sample dependency closure.")
        object.__setattr__(self, "lineage", catalog)
        object.__setattr__(self, "schema_digest", schema)
        object.__setattr__(self, "content_digest", canonical_digest({
            "role": self.role, "samples": samples, "schema_digest": schema,
            "dataset_id": self.dataset_id, "panel_digest": self.panel_digest,
            "evidence_class": self.evidence_class, "series_identities": self.series_identities,
            "lineage_digest": catalog.content_digest,
        }))

    def subset(self, keys, *, role=None):
        """Canonical subset for OOF; outer membership is never relabeled."""
        if not isinstance(keys, (tuple, list)) or not keys:
            raise ContractError("INVALID_DATASET_SUBSET", "A nonempty sequence of sample keys is required.")
        try:
            requested = set(keys)
        except TypeError:
            raise ContractError("INVALID_DATASET_SUBSET", "Sample keys must be immutable symbol/date tuples.") from None
        existing = {sample.key for sample in self.samples}
        if len(requested) != len(keys) or not requested.issubset(existing):
            raise ContractError("INVALID_DATASET_SUBSET", "Subset keys must be unique existing partition members.")
        return replace(self, samples=tuple(sample for sample in self.samples if sample.key in requested),
                       role=self.role if role is None else role, lineage=None)

    @property
    def real_readiness_eligible(self):
        return False

    @property
    def lineage_status(self):
        return self.lineage.completeness


@dataclass(frozen=True, slots=True)
class DroppedSample:
    symbol: str
    trading_date: date
    origin_partition: Partition
    reasons: tuple[str, ...]
    target_end_session: date | None
    feature_available_at: datetime | None
    target_available_at: datetime | None
    latest_retrieved_at: datetime

    def __post_init__(self):
        if (self.symbol not in _APPROVED_STOCKS or type(self.trading_date) is not date
                or not isinstance(self.origin_partition, Partition)
                or not isinstance(self.reasons, (tuple, list)) or not self.reasons
                or any(not isinstance(reason, str) or not reason.strip() for reason in self.reasons)
                or not _aware(self.latest_retrieved_at)
                or self.feature_available_at is not None and not _aware(self.feature_available_at)
                or self.target_available_at is not None and not _aware(self.target_available_at)
                or self.target_end_session is not None and (type(self.target_end_session) is not date
                                                          or self.target_end_session <= self.trading_date)):
            raise ContractError("INVALID_DROPPED_SAMPLE", "Dropped rows require explicit keys, reasons and original clock semantics.")
        object.__setattr__(self, "reasons", tuple(sorted(set(self.reasons))))


def _resolved_split_dates(dates, config):
    """Apply the declared split to unfiltered global observation dates only."""
    if len(dates) < 3:
        raise ContractError("INSUFFICIENT_SPLIT_DATES", "At least three global stock dates are required.")
    if config.ratios is not None:
        first = floor(len(dates) * config.ratios[0])
        second = floor(len(dates) * sum(config.ratios[:2]))
        if not 0 < first < second < len(dates):
            raise ContractError("INSUFFICIENT_SPLIT_DATES", "Ratios must allocate at least one date to each partition.")
        return dates[first], dates[second]
    boundaries = config.cutoff_dates
    if any(value not in dates for value in boundaries) or boundaries[0] == dates[0]:
        raise ContractError("INVALID_SPLIT_DATES", "Cutoff dates must identify observed first-held-out stock dates with earlier training data.")
    return boundaries


def _date_partition(session, boundaries):
    return (Partition.TRAIN if session < boundaries[0] else
            Partition.VALIDATION if session < boundaries[1] else Partition.TEST)


@dataclass(frozen=True, slots=True)
class TemporalDataset:
    train: DatasetPartition
    validation: DatasetPartition
    test: DatasetPartition
    dropped: tuple[DroppedSample, ...]
    split_dates: tuple[date, date]
    global_dates: tuple[date, ...]
    split_config: TemporalSplitConfig
    feature_digest: str
    label_digest: str
    content_digest: str = field(init=False)

    def __post_init__(self):
        partitions = (self.train, self.validation, self.test)
        if any(not isinstance(item, DatasetPartition) or item.role is not role for item, role in zip(partitions, Partition)):
            raise ContractError("INVALID_TEMPORAL_DATASET", "Train, Validation and Test partitions must retain their roles.")
        identity = lambda item: (item.dataset_id, item.panel_digest, item.schema_digest, item.evidence_class, dict(item.series_identities))
        if (any(identity(item) != identity(self.train) for item in partitions)
                or not isinstance(self.split_config, TemporalSplitConfig)
                or not _digest(self.feature_digest) or not _digest(self.label_digest)):
            raise ContractError("INVALID_TEMPORAL_DATASET", "All partitions must share one bound input and feature schema.")
        for name in ("dropped", "split_dates", "global_dates"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)):
                raise ContractError("INVALID_TEMPORAL_DATASET", "Explicit immutable dataset metadata is required.")
            object.__setattr__(self, name, tuple(values))
        if (len(self.split_dates) != 2 or any(type(value) is not date for value in self.split_dates)
                or not self.global_dates or any(type(value) is not date for value in self.global_dates)
                or self.global_dates != tuple(sorted(set(self.global_dates)))
                or self.split_dates[0] >= self.split_dates[1]
                or any(value not in self.global_dates for value in self.split_dates)
                or any(not isinstance(value, DroppedSample) for value in self.dropped)):
            raise ContractError("INVALID_TEMPORAL_DATASET", "Split dates and dropped-row lineage must reconcile.")
        boundaries = self.split_dates
        if boundaries != _resolved_split_dates(self.global_dates, self.split_config):
            raise ContractError("INVALID_TEMPORAL_SPLIT_BINDING", "Split dates must match the declared rule over unfiltered global dates.")
        for item in partitions:
            if any(sample.origin_partition is not item.role or sample.trading_date not in self.global_dates
                   or _date_partition(sample.trading_date, boundaries) is not item.role
                   for sample in item.samples):
                raise ContractError("INVALID_TEMPORAL_MEMBERSHIP", "Outer partitions cannot overlap or change global-date membership.")
        retained_keys = {sample.key for item in partitions for sample in item.samples}
        dropped_keys = tuple((sample.symbol, sample.trading_date) for sample in self.dropped)
        if (dropped_keys != tuple(sorted(set(dropped_keys)))
                or retained_keys.intersection(dropped_keys)
                or any(sample.trading_date not in self.global_dates
                       or _date_partition(sample.trading_date, boundaries) is not sample.origin_partition
                       or sample.symbol not in self.train.series_identities for sample in self.dropped)):
            raise ContractError("INVALID_DROPPED_MEMBERSHIP", "Dropped sample keys must be canonical, disjoint and retain their original date partition.")
        observed_keys = retained_keys.union(dropped_keys)
        if {session for _, session in observed_keys} != set(self.global_dates):
            raise ContractError("INCOMPLETE_DATASET_ACCOUNTING", "Every unfiltered global date must retain observed or explicitly dropped rows.")
        for item in partitions:
            for sample in item.samples:
                if any((sample.symbol, session) not in observed_keys
                       for session in (*sample.source_sessions, sample.target_end_session)):
                    raise ContractError("INCOMPLETE_DATASET_ACCOUNTING", "Every observed source and successor row must be retained or explicitly dropped.")
        for item, boundary, instant in zip(partitions[:2], boundaries, self.split_config.boundary_instants):
            if any(sample.target_end_session >= boundary or sample.known_through >= instant for sample in item.samples):
                raise ContractError("UNPURGED_TEMPORAL_OVERLAP", "A retained target or knowledge instant overlaps the next partition.")
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": "1.0.0", "partitions": tuple(item.content_digest for item in partitions),
            "dropped": self.dropped, "split_dates": self.split_dates, "global_dates": self.global_dates,
            "split_config": self.split_config, "feature_digest": self.feature_digest, "label_digest": self.label_digest,
        }))

    @property
    def partitions(self):
        return MappingProxyType({Partition.TRAIN: self.train, Partition.VALIDATION: self.validation, Partition.TEST: self.test})

    @property
    def schema_digest(self):
        return self.train.schema_digest

    @property
    def real_readiness_eligible(self):
        return False


def build_temporal_dataset(panel: DailyPanel, features: FeatureSet, split_config: TemporalSplitConfig) -> TemporalDataset:
    """Recompute labels/features, group global dates, then drop/purge explicitly.

    Retained None features are untouched for a later Train-fitted imputer.
    Decisions at or after explicit outcome availability are dropped in every
    partition; late retrieval cannot turn a known outcome into a forecast.
    Supplied cutoffs cannot exceed the earliest known feature decision instant
    on either first-held-out global date. All-unknown boundary clocks fail even
    with drop policy, because the requested boundary cannot be validated.
    """
    if not isinstance(panel, DailyPanel) or not isinstance(features, FeatureSet) or not isinstance(split_config, TemporalSplitConfig):
        raise ContractError("INVALID_DATASET_INPUT", "Typed panel, features and temporal split configuration are required.")
    rebuilt = build_daily_features(panel, features.config, prediction_as_of=(
        features.prediction_as_of if features.config.market_context is not None else None))
    if features != rebuilt:
        raise ContractError("DATASET_FEATURE_BINDING_MISMATCH", "Features must exactly match their recomputed panel and configuration.")
    labels = generate_daily_labels(panel)
    dates = tuple(sorted({row.trading_date for row in labels.rows}))
    split_dates = _resolved_split_dates(dates, split_config)
    for boundary, instant in zip(split_dates, split_config.boundary_instants):
        clocks = [row.prediction_as_of or max(row.available_at, row.latest_retrieved_at) for row in features.rows
                  if row.symbol in panel.universe.stock_tickers and row.trading_date == boundary and row.available_at is not None]
        if not clocks:
            raise ContractError("UNKNOWN_BOUNDARY_KNOWLEDGE", "First-held-out date has no known feature decision instant.")
        if instant > min(clocks):
            raise ContractError("SPLIT_CUTOFF_AFTER_DECISION", "A boundary cutoff cannot follow the earliest held-out feature decision.")
    by_key, kept, dropped = features.by_key, {role: [] for role in Partition}, []
    for label in labels.rows:
        feature = by_key[label.key]
        role = _date_partition(label.trading_date, split_dates)
        reasons = []
        if label.target is None:
            reasons.append("UNLABELED_OUTCOME:" + label.unlabeled_reason)
        if split_config.warmup_policy == "drop" and any(value is None for value in feature.values):
            reasons.append("WARMUP_OR_UNDEFINED_FEATURE")
        latest_retrieved = max(feature.latest_retrieved_at, label.latest_retrieved_at)
        if not reasons:
            unknown = []
            if feature.available_at is None:
                unknown.append("UNKNOWN_FEATURE_AVAILABILITY")
            if label.target_available_at is None:
                unknown.append("UNKNOWN_TARGET_AVAILABILITY")
            if unknown and split_config.unknown_time_policy == "error":
                raise ContractError("UNKNOWN_SAMPLE_KNOWLEDGE", "Sample availability cannot be inferred from retrieval time.")
            reasons.extend(unknown)
            if not unknown:
                decision = feature.prediction_as_of or max(feature.available_at, feature.latest_retrieved_at)
                if decision >= label.target_available_at:
                    reasons.append("FEATURE_DECISION_NOT_BEFORE_OUTCOME")
                if role is not Partition.TEST:
                    offset = 0 if role is Partition.TRAIN else 1
                    if label.target_end_session >= split_dates[offset]:
                        reasons.append("TARGET_OVERLAPS_NEXT_PARTITION")
                    if max(decision, label.target_available_at, latest_retrieved) >= split_config.boundary_instants[offset]:
                        reasons.append("KNOWLEDGE_OVERLAPS_NEXT_PARTITION")
        if reasons:
            dropped.append(DroppedSample(label.symbol, label.trading_date, role, tuple(sorted(reasons)),
                                         label.target_end_session, feature.available_at, label.target_available_at, latest_retrieved))
            continue
        kept[role].append(Sample(
            label.symbol, label.trading_date, feature.values, label.target, label.target_end_session,
            label.target_available_at, feature.available_at, feature.latest_retrieved_at, latest_retrieved,
            feature.input_end_session, feature.source_sessions,
            feature.source_record_ids + (label.successor_provenance.source_record_id,),
            feature.source_provenance, label.current_provenance, label.successor_provenance, role,
            feature.source_lineages, label.current_lineage, label.successor_lineage,
            feature.context_dependencies, feature.prediction_as_of,
        ))
    identities = {row.symbol: (row.source, row.exchange, row.currency, row.adjustment_policy)
                  for row in panel.records if row.symbol in panel.universe.stock_tickers}
    partitions = []
    for role in Partition:
        if not kept[role]:
            raise ContractError("EMPTY_DATASET_PARTITION", "A partition has no eligible samples after explicit filtering and purging.", field=role.value)
        partitions.append(DatasetPartition(role, tuple(kept[role]), features.names, features.config, features.feature_version,
                                           panel.dataset_id, panel.content_digest, panel.evidence_class, identities))
    return TemporalDataset(*partitions, tuple(dropped), split_dates, dates, split_config, features.content_digest, labels.content_digest)


__all__ = ["Partition", "Sample", "DatasetPartition", "TemporalSplitConfig", "TemporalDataset",
           "build_temporal_dataset", "feature_schema_digest"]
