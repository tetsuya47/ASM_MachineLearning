"""Provisional Intraday horizon and nullable dataset contracts, without labels.

No horizon is production approved. This module does not derive outcomes, split
data, select a target, train a model or call Daily label/feature implementations.
"""

from dataclasses import dataclass, field, replace
from types import MappingProxyType

from asm_ml.core.errors import ContractError
from asm_ml.data.readiness.evidence import canonical_digest
from .contracts import IntradayHorizon
from .features import FEATURE_VERSION, IntradayFeatureRow, IntradayFeatureSet
from .schema import _identifier


def _invalid(code="INVALID_INTRADAY_DATASET", message="A bound provisional Intraday dataset contract is required."):
    raise ContractError(code, message)


@dataclass(frozen=True, slots=True)
class IntradayTargetSpec:
    horizon: IntradayHorizon
    schema_version: str = "intraday-target-v1"
    status: str = field(default="PROVISIONAL", init=False)
    production_approved: bool = field(default=False, init=False)
    rule: str = field(default="intraday_future_close_gt_current_close", init=False)
    boundary_policy: str = field(default="same_contiguous_session_segment", init=False)
    content_digest: str = field(init=False)

    def __post_init__(self):
        if self.schema_version != "intraday-target-v1" or type(self.horizon) is not IntradayHorizon:
            _invalid("INVALID_INTRADAY_TARGET", "An explicit existing Intraday horizon is required; Daily targets cannot be substituted.")
        horizon = replace(self.horizon)
        if horizon.feature_version != FEATURE_VERSION:
            _invalid("INTRADAY_TARGET_VERSION_MISMATCH", "Target and feature namespaces must agree.")
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "horizon": horizon, "status": self.status,
            "production_approved": self.production_approved, "rule": self.rule,
            "boundary_policy": self.boundary_policy,
        }))

    @property
    def label_definition(self):
        return MappingProxyType({
            1: "close after the explicitly supplied forward bars > current close",
            0: "close after the explicitly supplied forward bars <= current close",
        })


@dataclass(frozen=True, slots=True)
class IntradayDatasetRow:
    features: IntradayFeatureRow
    target: None = None
    target_status: str = field(default="NOT_COMPUTED_PROVISIONAL", init=False)

    def __post_init__(self):
        if type(self.features) is not IntradayFeatureRow or self.target is not None:
            _invalid("INTRADAY_LABELS_NOT_COMPUTED", "This phase retains explicitly unlabeled Intraday rows; no outcomes are fabricated.")
        checked = replace(self.features)
        if checked.content_digest != self.features.content_digest:
            _invalid("INTRADAY_DATASET_BINDING_CHANGED", "A feature row no longer matches its recorded source/cutoff binding.")
        object.__setattr__(self, "features", checked)

    @property
    def key(self):
        return self.features.key

    @property
    def content_digest(self):
        return canonical_digest({"features": self.features.content_digest,
                                 "target": None, "target_status": self.target_status})


@dataclass(frozen=True, slots=True)
class IntradayDataset:
    dataset_id: str
    dataset_version: str
    features: IntradayFeatureSet
    target_spec: IntradayTargetSpec
    rows: tuple[IntradayDatasetRow, ...]
    schema_version: str = "intraday-dataset-v1"
    status: str = field(default="UNLABELED_PROVISIONAL", init=False)
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (self.schema_version != "intraday-dataset-v1" or not _identifier(self.dataset_id)
                or not _identifier(self.dataset_version) or type(self.features) is not IntradayFeatureSet
                or type(self.target_spec) is not IntradayTargetSpec or not isinstance(self.rows, (tuple, list))
                or not self.rows or any(type(row) is not IntradayDatasetRow for row in self.rows)):
            _invalid()
        features, target = replace(self.features), replace(self.target_spec)
        if (features.content_digest != self.features.content_digest
                or target.content_digest != self.target_spec.content_digest
                or features.interval is not target.horizon.interval
                or features.feature_version != target.horizon.feature_version):
            _invalid("INTRADAY_DATASET_SCHEMA_MISMATCH", "Dataset, feature and provisional horizon versions/intervals must agree exactly.")
        rows = tuple(replace(row) for row in self.rows)
        if (tuple(row.key for row in rows) != tuple(row.key for row in features.rows)
                or any(row.features.content_digest != feature.content_digest
                       for row, feature in zip(rows, features.rows))):
            _invalid("INTRADAY_DATASET_BINDING_CHANGED", "Unlabeled dataset rows must preserve every actual feature row in order.")
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "target_spec", target)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version, "features": features.content_digest,
            "target": target.content_digest, "rows": tuple(row.content_digest for row in rows),
            "status": self.status,
        }))

    @property
    def horizon(self):
        return self.target_spec.horizon.horizon

    @property
    def feature_version(self):
        return self.features.feature_version

    @property
    def real_readiness_eligible(self):
        return False

    @property
    def production_readiness(self):
        return "BLOCKED"


def build_intraday_dataset(features, target, *, dataset_id, dataset_version):
    if type(features) is not IntradayFeatureSet or type(target) is not IntradayTargetSpec:
        _invalid()
    return IntradayDataset(dataset_id, dataset_version, features, target,
                           tuple(IntradayDatasetRow(row) for row in features.rows))


__all__ = ["IntradayTargetSpec", "IntradayDatasetRow", "IntradayDataset", "build_intraday_dataset"]
