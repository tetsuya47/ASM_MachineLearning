"""Closed JSON graph for existing Daily metadata contracts; never Python code.

The type vocabulary is fixed here. No module/class name in an artifact is
imported or resolved. Derived fields are checked after normal constructors run.
"""

from collections.abc import Mapping
from dataclasses import fields
from datetime import date, datetime
from decimal import Decimal, DecimalException
from enum import Enum
from math import isfinite

from asm_ml.core.errors import ContractError
from asm_ml.data.lineage import RecordLineage, SourceLineageCatalog, SourceSeriesIdentity
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.features.context import ContextDependency, ContextStatus, MarketContextConfig
from asm_ml.features.daily import FeatureConfig
from asm_ml.forecasting.datasets import DatasetPartition, Partition, Sample
from asm_ml.forecasting.modeling import DailyModelMetadata
from asm_ml.forecasting.training import (
    GradientBoostingConfig, ModelKind, ModelManifest, SupplementalModelKind,
    TrainingBoundaryEvidence, TrainingConfig, training_validation_scope,
)


_TYPES = {kind.__name__: kind for kind in (
    DailyModelMetadata, ModelManifest, TrainingBoundaryEvidence, TrainingConfig,
    GradientBoostingConfig, DatasetPartition, Sample, FeatureConfig,
    MarketContextConfig, ContextDependency, ProviderProvenance,
    SourceSeriesIdentity, RecordLineage, SourceLineageCatalog,
)}
_ENUMS = {kind.__name__: kind for kind in (
    ModelKind, SupplementalModelKind, Partition, EvidenceClass, ContextStatus,
)}
_MAX_NODES = 100_000
_MAX_ITEMS = 2_000_000


def _invalid():
    raise ContractError("ARTIFACT_METADATA_INVALID", "Artifact metadata does not satisfy the supported Daily contracts.")


@training_validation_scope
def encode_metadata(metadata):
    """Encode known values without repr, executable hooks or path resolution."""
    nodes, memo, active = [], {}, set()
    count = 0

    def encode(value, depth=0):
        nonlocal count
        count += 1
        if depth > 96 or count > _MAX_ITEMS:
            _invalid()
        kind = type(value)
        if value is None or kind in (str, bool, int):
            return value
        if kind is float:
            if not isfinite(value):
                _invalid()
            return {"float": value.hex()}
        if kind is datetime:
            if value.tzinfo is None or value.utcoffset() is None:
                _invalid()
            return {"datetime": value.isoformat()}
        if kind is date:
            return {"date": value.isoformat()}
        if kind is Decimal:
            if not value.is_finite():
                _invalid()
            return {"decimal": str(value)}
        if isinstance(value, Enum):
            if _ENUMS.get(kind.__name__) is not kind:
                _invalid()
            return {"enum": kind.__name__, "value": value.value}
        if isinstance(value, Mapping):
            return {"mapping": [[encode(key, depth + 1), encode(item, depth + 1)]
                                for key, item in value.items()]}
        if kind in (tuple, list, frozenset):
            return {kind.__name__: [encode(item, depth + 1) for item in value]}
        if _TYPES.get(kind.__name__) is not kind:
            _invalid()
        identity = id(value)
        if identity in active:
            _invalid()
        if identity in memo:
            return {"ref": memo[identity]}
        if len(nodes) >= _MAX_NODES:
            _invalid()
        index = len(nodes)
        memo[identity] = index
        nodes.append(None)
        active.add(identity)
        args, checks = {}, {}
        for item in fields(value):
            (args if item.init else checks)[item.name] = encode(getattr(value, item.name), depth + 1)
        nodes[index] = {"type": kind.__name__, "args": args, "checks": checks}
        active.remove(identity)
        return {"ref": index}

    if type(metadata) is not DailyModelMetadata:
        _invalid()
    try:
        root = encode(metadata)
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        _invalid()
    return {"version": "1.0.0", "root": root, "nodes": nodes}


@training_validation_scope
def decode_metadata(payload):
    """Revalidate every leaf and derived digest through existing constructors."""
    if (type(payload) is not dict or set(payload) != {"version", "root", "nodes"}
            or payload["version"] != "1.0.0" or type(payload["nodes"]) is not list
            or not 1 <= len(payload["nodes"]) <= _MAX_NODES):
        _invalid()
    nodes, cache, active = payload["nodes"], {}, set()
    count = 0

    def decode(value, depth=0):
        nonlocal count
        count += 1
        if depth > 96 or count > _MAX_ITEMS:
            _invalid()
        if value is None or type(value) in (str, bool, int):
            return value
        if type(value) is not dict:
            _invalid()
        keys = set(value)
        if keys == {"ref"}:
            index = value["ref"]
            if type(index) is not int or not 0 <= index < len(nodes) or index in active:
                _invalid()
            if index in cache:
                return cache[index]
            node = nodes[index]
            if type(node) is not dict or set(node) != {"type", "args", "checks"}:
                _invalid()
            kind = _TYPES.get(node["type"]) if type(node["type"]) is str else None
            if kind is None or type(node["args"]) is not dict or type(node["checks"]) is not dict:
                _invalid()
            if (set(node["args"]) != {item.name for item in fields(kind) if item.init}
                    or set(node["checks"]) != {item.name for item in fields(kind) if not item.init}):
                _invalid()
            active.add(index)
            obj = kind(**{key: decode(item, depth + 1) for key, item in node["args"].items()})
            for key, item in node["checks"].items():
                if getattr(obj, key) != decode(item, depth + 1):
                    _invalid()
            active.remove(index)
            cache[index] = obj
            return obj
        if keys == {"enum", "value"}:
            kind = _ENUMS.get(value["enum"]) if type(value["enum"]) is str else None
            if kind is None:
                _invalid()
            return kind(value["value"])
        if len(keys) != 1:
            _invalid()
        tag = next(iter(keys))
        item = value[tag]
        if tag in ("float", "datetime", "date", "decimal"):
            if type(item) is not str or len(item) > 1024:
                _invalid()
            if tag == "float":
                result = float.fromhex(item)
                if not isfinite(result):
                    _invalid()
                return result
            if tag == "decimal":
                result = Decimal(item)
                if not result.is_finite():
                    _invalid()
                return result
            return datetime.fromisoformat(item) if tag == "datetime" else date.fromisoformat(item)
        if tag in ("tuple", "list", "frozenset", "mapping"):
            if type(item) is not list or len(item) > _MAX_ITEMS:
                _invalid()
            if tag == "mapping":
                result = {}
                for pair in item:
                    if type(pair) is not list or len(pair) != 2:
                        _invalid()
                    key = decode(pair[0], depth + 1)
                    if key in result:
                        _invalid()
                    result[key] = decode(pair[1], depth + 1)
                return result
            result = [decode(child, depth + 1) for child in item]
            return tuple(result) if tag == "tuple" else frozenset(result) if tag == "frozenset" else result
        _invalid()

    try:
        result = decode(payload["root"])
        if type(result) is not DailyModelMetadata or len(cache) != len(nodes):
            _invalid()
        return result
    except ContractError:
        raise ContractError("ARTIFACT_METADATA_INVALID", "Artifact metadata does not satisfy the supported Daily contracts.") from None
    except (AttributeError, KeyError, TypeError, ValueError, DecimalException, OverflowError, RecursionError):
        _invalid()


__all__ = ["encode_metadata", "decode_metadata"]
