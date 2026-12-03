"""Load four explicit JSON-compatible YAML 1.2 documents.

Only the JSON subset of YAML 1.2 is accepted. This deliberate, documented
restriction avoids installing a parser or implementing an unsafe custom YAML
parser during the controlled foundation phase.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

SCHEMA_VERSION = "1.0.0"
PROVIDER_REGISTRY_SCHEMA_VERSION = "2.0.0"
IMPLEMENTED_VN_MARKET_DATA_PROVIDER_IDS = frozenset({
    "dnse_vn_market_data",
    "vietcap_vn_market_data",
})
CONFIG_FILENAMES = (
    "project.yaml", "universe.yaml", "data_sources.yaml", "validation.yaml"
)


class ConfigurationError(ValueError):
    """Invalid configuration, with a stable code and field location."""

    code = "CONFIG_INVALID"

    def __init__(self, field: str, message: str) -> None:
        self.field = field
        super().__init__(f"{self.code}: {field}: {message}")


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    name: str
    version: str
    python_target: str
    problem_type: str
    horizon_sessions: int
    target_rule: str
    positive_label: int
    other_label: int
    last_session_policy: str
    market_timezone: str
    storage_timezone: str
    history_min_years: int
    history_max_years: int
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class UniverseConfig:
    stock_tickers: tuple[str, ...]
    market_indices: tuple[str, ...]
    cross_sector_status: str
    schema_version: str = SCHEMA_VERSION

    @property
    def all_tickers(self) -> tuple[str, ...]:
        return self.stock_tickers + self.market_indices


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    provider_id: str
    provider_name: str
    priority: int | None
    role: str
    required_for_asm: bool
    supported_data_types: tuple[str, ...]
    availability_status: str
    access_status: str
    capabilities_verified: bool
    provenance_requirements: tuple[str, ...]
    provider_type: str = "securities_market_data_provider"
    permission_status: str = "unverified"
    verification_status: str = "unverified"
    supported_instruments: object = None
    supported_exchanges: object = None
    supported_intervals: object = None
    historical_coverage: object = None
    adjustment_policy: str = "unknown"
    retrieval_timestamp: str | None = None
    data_availability_evidence: object = None
    rate_limit_information: object = None
    integration_status: str = "not_started"
    integration_evidence: object = None
    permitted_use_cases: tuple[str, ...] = ()
    permission_evidence_ref: str | None = None
    credential_mode: str = "unknown"
    required_environment_variables: tuple[str, ...] = ()
    credential_configuration_evidence_ref: str | None = None


@dataclass(frozen=True, slots=True)
class SelectionPolicyConfig:
    """Provider-neutral selection policy, independent of provider status."""

    selected_provider_id: str | None
    mandatory_provider_ids: tuple[str, ...]
    required_data_type: str
    required_interval: str
    required_exchange: str | None
    history_min_years: int
    history_max_years: int
    require_verified_capabilities: bool
    require_permitted_access_and_use: bool
    require_provenance: bool
    require_data_quality: bool
    reproducibility: str
    synthetic_data_allowed_for_training_or_acceptance: bool


@dataclass(frozen=True, slots=True)
class NormalizedContractConfig:
    """Versioned target contract metadata; not a runtime record itself."""

    status: str
    required_fields: tuple[str, ...]
    price_series_policy: str


@dataclass(frozen=True, slots=True)
class RuntimeCompatibilityConfig:
    status: str
    usage: str
    legacy_loader_schema_version: str
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ValidationConfig:
    required_currency: str
    invalid_records_policy: str
    missing_sessions_policy: str
    availability_policy: str
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class FoundationConfig:
    project: ProjectConfig
    universe: UniverseConfig
    sources: tuple[ProviderConfig, ...]
    validation: ValidationConfig
    selection_policy: SelectionPolicyConfig | None = None
    normalized_contract: NormalizedContractConfig | None = None
    runtime_compatibility: RuntimeCompatibilityConfig | None = None


def _mapping(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(k, str) for k in value):
        raise ConfigurationError(field, "must be a string-keyed mapping")
    return value


def _keys(doc: Mapping[str, Any], expected: set[str], field: str) -> None:
    missing = expected - doc.keys()
    extra = doc.keys() - expected
    if missing or extra:
        raise ConfigurationError(
            field, f"missing keys {sorted(missing)}; unknown keys {sorted(extra)}"
        )


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ConfigurationError(field, "must be a nonempty trimmed string")
    return value


def _integer(value: object, field: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ConfigurationError(field, f"must be an integer >= {minimum}")
    return value


def _boolean(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise ConfigurationError(field, "must be a boolean")
    return value


def _choice(value: object, options: set[str], field: str) -> str:
    text = _text(value, field)
    if text not in options:
        raise ConfigurationError(field, f"must be one of {sorted(options)}")
    return text


def _strings(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigurationError(field, "must be a nonempty list")
    items = tuple(_text(v, field) for v in value)
    if len(items) != len(set(items)):
        raise ConfigurationError(field, "must not contain duplicates")
    return items


def _document(value: object, expected: set[str], field: str) -> Mapping[str, Any]:
    doc = _mapping(value, field)
    _keys(doc, expected | {"schema_version"}, field)
    if doc["schema_version"] != SCHEMA_VERSION:
        raise ConfigurationError(field, "unsupported schema_version")
    return doc


def _document_schema(value: object, expected: set[str], field: str, version: str) -> Mapping[str, Any]:
    """Validate an exact document shape for a selected schema version."""
    doc = _mapping(value, field)
    _keys(doc, expected | {"schema_version"}, field)
    if doc["schema_version"] != version:
        raise ConfigurationError(field, f"unsupported schema_version (expected {version})")
    return doc


def _nullable_text(value: object, field: str) -> str | None:
    if value is None:
        return None
    return _text(value, field)


def _optional_strings(value: object, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ConfigurationError(field, "must be a list or null")
    items = tuple(_text(item, field) for item in value)
    if len(items) != len(set(items)):
        raise ConfigurationError(field, "must not contain duplicates")
    return items


def _freeze_config(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_config(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_config(item) for item in value)
    return value


def _parse_provider_registry_v2(data_sources: Mapping[str, Any]) -> tuple[
    tuple[ProviderConfig, ...], SelectionPolicyConfig, NormalizedContractConfig,
    RuntimeCompatibilityConfig,
]:
    expected = {"policy_revision", "runtime_compatibility", "selection_policy",
                "normalized_contract", "providers"}
    s = _document_schema(data_sources, expected, "data_sources", PROVIDER_REGISTRY_SCHEMA_VERSION)
    _choice(
        s["policy_revision"],
        {"phase_1.2", "phase_1.3", "phase_1.4.2_vn_market_data"},
        "data_sources.policy_revision",
    )
    compatibility = _mapping(s["runtime_compatibility"], "data_sources.runtime_compatibility")
    _keys(compatibility, {"status", "usage", "legacy_loader_schema_version", "reason"},
          "data_sources.runtime_compatibility")
    runtime_compatibility = RuntimeCompatibilityConfig(
        _text(compatibility["status"], "data_sources.runtime_compatibility.status"),
        _text(compatibility["usage"], "data_sources.runtime_compatibility.usage"),
        _text(compatibility["legacy_loader_schema_version"],
              "data_sources.runtime_compatibility.legacy_loader_schema_version"),
        _text(compatibility["reason"], "data_sources.runtime_compatibility.reason"),
    )
    if runtime_compatibility.legacy_loader_schema_version != SCHEMA_VERSION:
        raise ConfigurationError("data_sources.runtime_compatibility.legacy_loader_schema_version",
                                 "must identify the runtime config schema")
    if runtime_compatibility.status not in {"supported_v2_legacy_v1", "blocked_pending_loader_update"}:
        raise ConfigurationError("data_sources.runtime_compatibility.status", "unsupported compatibility status")
    if runtime_compatibility.usage not in {"runtime_config", "policy_registry_only"}:
        raise ConfigurationError("data_sources.runtime_compatibility.usage", "unsupported registry usage")
    if (runtime_compatibility.status == "supported_v2_legacy_v1") != (
        runtime_compatibility.usage == "runtime_config"
    ):
        raise ConfigurationError("data_sources.runtime_compatibility", "status and usage are inconsistent")
    selection = _mapping(s["selection_policy"], "data_sources.selection_policy")
    _keys(selection, {
        "design", "problem", "positive_label", "other_label", "target_rule",
        "horizon_trading_sessions", "universe_config", "required_data_type",
        "required_interval", "history_target_years", "required_exchange",
        "mandatory_provider_ids", "selected_provider_id", "candidate_list_exhaustive",
        "require_verified_capabilities", "require_permitted_access_and_use",
        "require_provenance", "require_data_quality", "reproducibility",
        "synthetic_data_allowed_for_training_or_acceptance", "asm_acceptance_requirement",
    }, "data_sources.selection_policy")
    if selection["design"] != "provider_adapter" or selection["problem"] != "daily_stock_classification":
        raise ConfigurationError("data_sources.selection_policy", "unsupported ASM source selection design/problem")
    if selection["universe_config"] != "configs/universe.yaml":
        raise ConfigurationError("data_sources.selection_policy.universe_config", "must reference the canonical universe config")
    _text(selection["asm_acceptance_requirement"], "data_sources.selection_policy.asm_acceptance_requirement")
    if selection["positive_label"] != 1 or selection["other_label"] != 0:
        raise ConfigurationError("data_sources.selection_policy", "ASM labels must be 1 and 0")
    if selection["target_rule"] != "next_close > current_close" or selection["horizon_trading_sessions"] != 1:
        raise ConfigurationError("data_sources.selection_policy", "ASM daily target policy is invalid")
    years = _mapping(selection["history_target_years"], "data_sources.selection_policy.history_target_years")
    _keys(years, {"minimum", "maximum"}, "data_sources.selection_policy.history_target_years")
    minimum = _integer(years["minimum"], "data_sources.selection_policy.history_target_years.minimum", 1)
    maximum = _integer(years["maximum"], "data_sources.selection_policy.history_target_years.maximum", minimum)
    if (minimum, maximum) != (5, 5):
        raise ConfigurationError("data_sources.selection_policy.history_target_years", "ASM history target is five years")
    selected = _nullable_text(selection["selected_provider_id"], "data_sources.selection_policy.selected_provider_id")
    if selected is not None and selected not in IMPLEMENTED_VN_MARKET_DATA_PROVIDER_IDS:
        raise ConfigurationError(
            "data_sources.selection_policy.selected_provider_id",
            "selected provider has no supported vn-market-data adapter",
        )
    mandatory = _optional_strings(selection["mandatory_provider_ids"], "data_sources.selection_policy.mandatory_provider_ids")
    required_exchange = _nullable_text(selection["required_exchange"], "data_sources.selection_policy.required_exchange")
    for name in ("candidate_list_exhaustive", "require_verified_capabilities",
                 "require_permitted_access_and_use", "require_provenance",
                 "require_data_quality", "synthetic_data_allowed_for_training_or_acceptance"):
        _boolean(selection[name], "data_sources.selection_policy." + name)
    if selection["synthetic_data_allowed_for_training_or_acceptance"] is not False:
        raise ConfigurationError("data_sources.selection_policy.synthetic_data_allowed_for_training_or_acceptance",
                                 "synthetic data cannot be accepted")
    policy = SelectionPolicyConfig(
        selected, mandatory,
        _text(selection["required_data_type"], "data_sources.selection_policy.required_data_type"),
        _text(selection["required_interval"], "data_sources.selection_policy.required_interval"),
        required_exchange, minimum, maximum,
        selection["require_verified_capabilities"], selection["require_permitted_access_and_use"],
        selection["require_provenance"], selection["require_data_quality"],
        _text(selection["reproducibility"], "data_sources.selection_policy.reproducibility"),
        selection["synthetic_data_allowed_for_training_or_acceptance"],
    )
    normalized = _mapping(s["normalized_contract"], "data_sources.normalized_contract")
    _keys(normalized, {"status", "required_fields", "price_series_policy"}, "data_sources.normalized_contract")
    required_fields = _strings(normalized["required_fields"], "data_sources.normalized_contract.required_fields")
    expected_fields = ("trading_date", "symbol", "instrument_type", "exchange", "open", "high",
                       "low", "close", "volume", "currency", "source", "retrieved_at",
                       "available_at", "adjustment_policy", "schema_version")
    if required_fields != expected_fields:
        raise ConfigurationError("data_sources.normalized_contract.required_fields", "unsupported normalized field set")
    contract = NormalizedContractConfig(
        _text(normalized["status"], "data_sources.normalized_contract.status"),
        required_fields,
        _text(normalized["price_series_policy"], "data_sources.normalized_contract.price_series_policy"),
    )
    providers_value = s["providers"]
    if not isinstance(providers_value, list) or not providers_value:
        raise ConfigurationError("data_sources.providers", "must be a nonempty list")
    providers: list[ProviderConfig] = []
    provider_keys = {
        "provider_id", "provider_name", "provider_type", "role", "required_for_asm",
        "supported_data_types",
        "availability_status", "access_status", "permission_status", "verification_status",
        "permitted_use_cases", "permission_evidence_ref", "credential_mode",
        "required_environment_variables", "credential_configuration_evidence_ref",
        "capabilities_verified", "supported_instruments", "supported_exchanges",
        "supported_intervals", "historical_coverage", "adjustment_policy",
        "retrieval_timestamp", "data_availability_evidence", "rate_limit_information",
    }
    optional_provider_keys = {"integration_status", "integration_evidence"}
    for index, item in enumerate(providers_value):
        field = f"data_sources.providers[{index}]"
        provider = _mapping(item, field)
        _keys(provider, provider_keys | (provider.keys() & optional_provider_keys), field)
        provider_id = _text(provider["provider_id"], field + ".provider_id")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", provider_id):
            raise ConfigurationError(field + ".provider_id", "invalid provider identifier")
        if provider["role"] != "candidate":
            raise ConfigurationError(field + ".role", "provider registry v2 requires candidate role")
        for name in ("required_for_asm", "capabilities_verified"):
            _boolean(provider[name], field + "." + name)
        supported_data_types = _strings(provider["supported_data_types"], field + ".supported_data_types")
        availability = _choice(provider["availability_status"], {"blocked", "unverified", "available", "unavailable"}, field + ".availability_status")
        access = _choice(provider["access_status"], {"needs_owner_input", "unverified", "approved", "denied"}, field + ".access_status")
        permission = _text(provider["permission_status"], field + ".permission_status")
        verification = _text(provider["verification_status"], field + ".verification_status")
        if permission not in {"unverified", "approved", "denied"}:
            raise ConfigurationError(field + ".permission_status", "unsupported permission status")
        if verification not in {"unverified", "verified"}:
            raise ConfigurationError(field + ".verification_status", "unsupported verification status")
        permitted_use_cases = _optional_strings(
            provider["permitted_use_cases"], field + ".permitted_use_cases"
        )
        permission_evidence_ref = _nullable_text(
            provider["permission_evidence_ref"], field + ".permission_evidence_ref"
        )
        credential_mode = _choice(
            provider["credential_mode"], {"none", "environment", "unknown"},
            field + ".credential_mode",
        )
        required_environment_variables = _optional_strings(
            provider["required_environment_variables"],
            field + ".required_environment_variables",
        )
        credential_configuration_evidence_ref = _nullable_text(
            provider["credential_configuration_evidence_ref"],
            field + ".credential_configuration_evidence_ref",
        )
        if credential_mode == "none" and required_environment_variables:
            raise ConfigurationError(field, "credential_mode none cannot declare environment variables")
        if credential_mode == "environment" and (
            not required_environment_variables or credential_configuration_evidence_ref is None
        ):
            raise ConfigurationError(field, "environment credentials require variable names and configuration evidence")
        if credential_mode == "unknown" and (
            required_environment_variables or credential_configuration_evidence_ref is not None
        ):
            raise ConfigurationError(field, "unknown credential mode cannot claim credential configuration")
        if permission == "approved" and (
            "ml_research" not in permitted_use_cases or permission_evidence_ref is None
        ):
            raise ConfigurationError(
                field,
                "approved permission requires ml_research scope and evidence reference",
            )
        integration_status = _choice(provider.get("integration_status", "not_started"),
                                     {"not_started", "integration_in_progress", "code_implemented"},
                                     field + ".integration_status")
        capabilities: dict[str, tuple[str, ...] | None] = {}
        for name in ("supported_instruments", "supported_exchanges", "supported_intervals"):
            capability = provider[name]
            capabilities[name] = None if capability is None else _optional_strings(capability, field + "." + name)
        for name in ("historical_coverage", "data_availability_evidence", "rate_limit_information",
                     "integration_evidence"):
            value = provider.get(name) if name == "integration_evidence" else provider[name]
            if value is not None and not isinstance(value, (str, Mapping)):
                raise ConfigurationError(field + "." + name, "must be an object, string or null")
        if provider["capabilities_verified"] and verification != "verified":
            raise ConfigurationError(field, "verified capabilities require verified status")
        retrieval_timestamp = _nullable_text(provider["retrieval_timestamp"], field + ".retrieval_timestamp")
        if retrieval_timestamp is not None:
            try:
                parsed_retrieval = datetime.fromisoformat(retrieval_timestamp.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ConfigurationError(field + ".retrieval_timestamp", "must be an ISO 8601 timestamp") from exc
            if parsed_retrieval.tzinfo is None or parsed_retrieval.utcoffset() is None:
                raise ConfigurationError(field + ".retrieval_timestamp", "must be timezone-aware")
        if selected == provider_id and (
            availability != "available" or access != "approved" or permission != "approved"
            or verification != "verified" or not provider["capabilities_verified"]
        ):
            raise ConfigurationError(field, "selected provider must be permitted and capability-verified")
        if selected == provider_id and policy.required_data_type not in supported_data_types:
            raise ConfigurationError(field, "selected provider does not declare the required data type")
        if selected == provider_id:
            if credential_mode == "unknown" or credential_configuration_evidence_ref is None:
                raise ConfigurationError(field, "selected provider credential configuration is unknown")
            if not {"STOCK", "INDEX"}.issubset(set(capabilities["supported_instruments"] or ())):
                raise ConfigurationError(field, "selected provider STOCK/INDEX capabilities are not verified")
            if "1D" not in set(capabilities["supported_intervals"] or ()):
                raise ConfigurationError(field, "selected provider daily interval is not verified")
        if availability == "available" and (access != "approved" or permission != "approved" or verification != "verified" or not provider["capabilities_verified"]):
            raise ConfigurationError(field, "available provider requires approved and verified metadata")
        providers.append(ProviderConfig(
            provider_id, _text(provider["provider_name"], field + ".provider_name"), None, "candidate",
            provider["required_for_asm"], supported_data_types, availability, access,
            provider["capabilities_verified"], ("provider_id", "source_record_id", "retrieved_at", "adjustment_policy"),
            _text(provider["provider_type"], field + ".provider_type"), permission, verification,
            capabilities["supported_instruments"], capabilities["supported_exchanges"], capabilities["supported_intervals"],
            _freeze_config(provider["historical_coverage"]), _text(provider["adjustment_policy"], field + ".adjustment_policy"),
            retrieval_timestamp, _freeze_config(provider["data_availability_evidence"]),
            _freeze_config(provider["rate_limit_information"]), integration_status,
            _freeze_config(provider.get("integration_evidence")),
            permitted_use_cases, permission_evidence_ref, credential_mode,
            required_environment_variables, credential_configuration_evidence_ref,
        ))
    ids = {item.provider_id for item in providers}
    if len(ids) != len(providers):
        raise ConfigurationError("data_sources.providers", "duplicate provider identifiers")
    if selected is not None and selected not in ids:
        raise ConfigurationError("data_sources.selection_policy.selected_provider_id", "unknown provider")
    if not set(mandatory).issubset(ids):
        raise ConfigurationError("data_sources.selection_policy.mandatory_provider_ids", "unknown provider")
    return tuple(providers), policy, contract, runtime_compatibility


def parse_config_documents(
    project: Mapping[str, Any],
    universe: Mapping[str, Any],
    data_sources: Mapping[str, Any],
    validation: Mapping[str, Any],
) -> FoundationConfig:
    """Validate in-memory documents; no filesystem or provider access."""
    p = _document(project, {
        "name", "version", "python_target", "problem_type", "horizon_sessions",
        "target_rule", "positive_label", "other_label", "last_session_policy",
        "market_timezone", "storage_timezone", "history_min_years",
        "history_max_years",
    }, "project")
    _choice(p["python_target"], {"3.12"}, "project.python_target")
    _choice(p["problem_type"], {"classification"}, "project.problem_type")
    if _integer(p["horizon_sessions"], "project.horizon_sessions", 1) != 1:
        raise ConfigurationError("project.horizon_sessions", "ASM uses one trading session")
    _choice(p["target_rule"], {"next_close > current_close"}, "project.target_rule")
    if (_integer(p["positive_label"], "project.positive_label") != 1
            or _integer(p["other_label"], "project.other_label") != 0):
        raise ConfigurationError("project", "ASM labels must be 1 and 0")
    _choice(p["last_session_policy"], {"unlabeled"}, "project.last_session_policy")
    market_timezone = _text(p["market_timezone"], "project.market_timezone")
    # Windows Python may not ship IANA tzdata. The approved fixed market name
    # is validated lexically; no timestamps are created or converted here.
    if market_timezone != "Asia/Ho_Chi_Minh":
        try:
            ZoneInfo(market_timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ConfigurationError("project.market_timezone", "unknown timezone") from exc
    _choice(p["storage_timezone"], {"UTC"}, "project.storage_timezone")
    minimum = _integer(p["history_min_years"], "project.history_min_years", 1)
    maximum = _integer(p["history_max_years"], "project.history_max_years", minimum)
    if (minimum, maximum) != (5, 5):
        raise ConfigurationError("project.history", "approved ASM history target is five years")
    project_config = ProjectConfig(
        _text(p["name"], "project.name"), _text(p["version"], "project.version"),
        p["python_target"], p["problem_type"], p["horizon_sessions"],
        p["target_rule"], p["positive_label"], p["other_label"],
        p["last_session_policy"], market_timezone, p["storage_timezone"],
        minimum, maximum,
    )

    u = _document(universe, {"instruments", "cross_sector_status"}, "universe")
    if not isinstance(u["instruments"], list) or not u["instruments"]:
        raise ConfigurationError("universe.instruments", "must be a nonempty list")
    targets: list[str] = []
    context: list[str] = []
    for index, item in enumerate(u["instruments"]):
        field = f"universe.instruments[{index}]"
        instrument = _mapping(item, field)
        _keys(instrument, {"ticker", "role"}, field)
        ticker = _text(instrument["ticker"], field + ".ticker")
        if not re.fullmatch(r"[A-Z][A-Z0-9]{0,19}", ticker):
            raise ConfigurationError(field + ".ticker", "must be a canonical uppercase symbol")
        role = _choice(instrument["role"], {"prediction_target", "market_context"}, field + ".role")
        (targets if role == "prediction_target" else context).append(ticker)
    combined = targets + context
    if not targets or not context or len(combined) != len(set(combined)):
        raise ConfigurationError("universe.instruments", "both roles must exist with unique symbols")
    universe_config = UniverseConfig(
        tuple(targets), tuple(context),
        _choice(u["cross_sector_status"], {
            "pending_lecturer_confirmation", "lecturer_confirmed"
        }, "universe.cross_sector_status"),
    )

    source_doc = _mapping(data_sources, "data_sources")
    source_version = source_doc.get("schema_version")
    if source_version == PROVIDER_REGISTRY_SCHEMA_VERSION:
        sources, selection_policy, normalized_contract, runtime_compatibility = (
            _parse_provider_registry_v2(source_doc)
        )
        v2_registry = True
    elif source_version == SCHEMA_VERSION:
        s = _document(source_doc, {"providers"}, "data_sources")
        v2_registry = False
    else:
        raise ConfigurationError("data_sources.schema_version", "unsupported schema_version")
    if not v2_registry:
        if not isinstance(s["providers"], list) or len(s["providers"]) < 2:
            raise ConfigurationError("data_sources.providers", "primary and supplementary providers required")
        providers: list[ProviderConfig] = []
        for index, item in enumerate(s["providers"]):
            field = f"data_sources.providers[{index}]"
            provider = _mapping(item, field)
            _keys(provider, {
            "provider_id", "provider_name", "priority", "role", "required_for_asm",
            "supported_data_types", "availability_status", "access_status",
            "capabilities_verified", "provenance_requirements",
            }, field)
            provider_id = _text(provider["provider_id"], field + ".provider_id")
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", provider_id):
                raise ConfigurationError(field + ".provider_id", "invalid provider identifier")
            requirements = _strings(provider["provenance_requirements"], field + ".provenance_requirements")
            mandatory = {"provider_id", "source_record_id", "retrieved_at", "adjustment_policy"}
            if not mandatory.issubset(requirements):
                raise ConfigurationError(field + ".provenance_requirements", "required provenance fields missing")
            providers.append(ProviderConfig(
                provider_id, _text(provider["provider_name"], field + ".provider_name"),
                _integer(provider["priority"], field + ".priority", 1),
                _choice(provider["role"], {"primary", "supplementary"}, field + ".role"),
                _boolean(provider["required_for_asm"], field + ".required_for_asm"),
                _strings(provider["supported_data_types"], field + ".supported_data_types"),
                _choice(provider["availability_status"], {
                    "blocked", "unverified", "available", "unavailable"
                }, field + ".availability_status"),
                _choice(provider["access_status"], {
                    "needs_owner_input", "unverified", "approved", "denied"
                }, field + ".access_status"),
                _boolean(provider["capabilities_verified"], field + ".capabilities_verified"),
                requirements,
            ))
        if len({v.provider_id for v in providers}) != len(providers):
            raise ConfigurationError("data_sources.providers", "duplicate provider identifiers")
        if len({v.priority for v in providers}) != len(providers):
            raise ConfigurationError("data_sources.providers", "duplicate priorities")
        by_id = {v.provider_id: v for v in providers}
        primary = by_id.get("vietstock")
        secondary = by_id.get("vietcap")
        if not primary or primary.role != "primary" or not primary.required_for_asm:
            raise ConfigurationError("data_sources", "Vietstock must remain the required primary source")
        if not secondary or secondary.role != "supplementary" or secondary.required_for_asm:
            raise ConfigurationError("data_sources", "Vietcap must remain supplementary")
        if len([v for v in providers if v.role == "primary"]) != 1:
            raise ConfigurationError("data_sources", "exactly one primary source required")
        if primary.priority != min(v.priority for v in providers):
            raise ConfigurationError("data_sources", "Vietstock must have first priority")
        for provider in providers:
            if provider.availability_status == "available" and (
                provider.access_status != "approved" or not provider.capabilities_verified
            ):
                raise ConfigurationError("data_sources", "available status requires approved access and verified capability")
        sources = tuple(providers)

    v = _document(validation, {
        "required_currency", "invalid_records_policy", "missing_sessions_policy",
        "availability_policy",
    }, "validation")
    currency = _text(v["required_currency"], "validation.required_currency")
    if not re.fullmatch(r"[A-Z]{3}", currency):
        raise ConfigurationError("validation.required_currency", "must be an uppercase three-letter code")
    validation_config = ValidationConfig(
        currency,
        _choice(v["invalid_records_policy"], {"quarantine_without_mutation"}, "validation.invalid_records_policy"),
        _choice(v["missing_sessions_policy"], {"explicit_expected_sessions_only"}, "validation.missing_sessions_policy"),
        _choice(v["availability_policy"], {"evidence_required_never_infer"}, "validation.availability_policy"),
    )
    return FoundationConfig(project_config, universe_config, tuple(sources), validation_config,
                            selection_policy if v2_registry else None,
                            normalized_contract if v2_registry else None,
                            runtime_compatibility if v2_registry else None)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConfigurationError("document", f"duplicate key {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ConfigurationError("document", f"nonfinite constant {value} is forbidden")


def load_config(config_dir: str | Path) -> FoundationConfig:
    """Read only four named files in an explicitly supplied config directory.

    No parent search, glob, recursive walk, dataset loading, network call or
    configuration-driven dynamic import is performed.
    """
    directory = Path(config_dir)
    documents: list[Mapping[str, Any]] = []
    for filename in CONFIG_FILENAMES:
        try:
            with (directory / filename).open("r", encoding="utf-8") as stream:
                document = json.load(
                    stream, object_pairs_hook=_unique_object,
                    parse_constant=_reject_constant,
                )
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ConfigurationError(
                filename, "cannot read JSON-compatible YAML 1.2 document"
            ) from exc
        documents.append(_mapping(document, filename))
    return parse_config_documents(*documents)
