"""Configuration tests use authored settings and temporary synthetic documents."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from asm_ml.config import ConfigurationError, load_config, parse_config_documents


@pytest.fixture
def documents():
    """Synthetic configuration, not market data or an approved real universe."""
    project = {
        "schema_version": "1.0.0", "name": "SYNTHETIC_TEST_PROJECT",
        "version": "0.1.0", "python_target": "3.12",
        "problem_type": "classification", "horizon_sessions": 1,
        "target_rule": "next_close > current_close", "positive_label": 1,
        "other_label": 0, "last_session_policy": "unlabeled",
        "market_timezone": "Asia/Ho_Chi_Minh", "storage_timezone": "UTC",
        "history_min_years": 2, "history_max_years": 3,
    }
    universe = {
        "schema_version": "1.0.0",
        "cross_sector_status": "pending_lecturer_confirmation",
        "instruments": [
            {"ticker": "SYN", "role": "prediction_target"},
            {"ticker": "TESTINDEX", "role": "market_context"},
        ],
    }
    providers = []
    for provider_id, role, priority, required in (
        ("vietstock", "primary", 1, True),
        ("vietcap", "supplementary", 2, False),
    ):
        providers.append({
            "provider_id": provider_id, "provider_name": "SYNTHETIC " + provider_id,
            "priority": priority, "role": role, "required_for_asm": required,
            "supported_data_types": ["daily_ohlcv"],
            "availability_status": "blocked", "access_status": "needs_owner_input",
            "capabilities_verified": False,
            "provenance_requirements": [
                "provider_id", "source_record_id", "retrieved_at", "adjustment_policy"
            ],
        })
    sources = {"schema_version": "1.0.0", "providers": providers}
    validation = {
        "schema_version": "1.0.0", "required_currency": "VND",
        "invalid_records_policy": "quarantine_without_mutation",
        "missing_sessions_policy": "explicit_expected_sessions_only",
        "availability_policy": "evidence_required_never_infer",
    }
    return [project, universe, sources, validation]


def test_pure_config_parser_keeps_targets_separate_and_does_not_mutate(documents):
    before = deepcopy(documents)
    config = parse_config_documents(*documents)
    assert config.universe.stock_tickers == ("SYN",)
    assert config.universe.market_indices == ("TESTINDEX",)
    assert config.project.horizon_sessions == 1
    assert config.sources[0].provider_id == "vietstock"
    assert config.sources[0].required_for_asm is True
    assert documents == before


def test_load_four_explicit_synthetic_files(tmp_path, documents):
    for name, document in zip(
        ("project.yaml", "universe.yaml", "data_sources.yaml", "validation.yaml"),
        documents, strict=True,
    ):
        (tmp_path / name).write_text(json.dumps(document), encoding="utf-8")
    assert load_config(tmp_path) == parse_config_documents(*documents)


def test_committed_config_is_the_single_universe_source():
    # A fixed source-relative config path, not dataset or repository discovery.
    config = load_config(Path(__file__).parents[2] / "configs")
    assert len(config.universe.stock_tickers) == 10
    assert len(config.universe.market_indices) == 6
    assert config.universe.cross_sector_status == "pending_lecturer_confirmation"
    assert config.selection_policy is not None
    assert config.selection_policy.selected_provider_id is None
    assert {item.provider_id for item in config.sources} >= {"dnse"}
    assert all(item.role == "candidate" for item in config.sources)
    assert all(item.verification_status == "unverified" for item in config.sources)


def _provider_v2(provider_id="synthetic_feed", **overrides):
    provider = {
        "provider_id": provider_id,
        "provider_name": "Synthetic feed",
        "provider_type": "securities_market_data_provider_candidate",
        "role": "candidate",
        "required_for_asm": False,
        "availability_status": "unverified",
        "access_status": "unverified",
        "permission_status": "unverified",
        "verification_status": "unverified",
        "capabilities_verified": False,
        "supported_instruments": None,
        "supported_exchanges": None,
        "supported_intervals": None,
        "historical_coverage": None,
        "adjustment_policy": "unknown",
        "retrieval_timestamp": None,
        "data_availability_evidence": None,
        "rate_limit_information": None,
        "integration_status": "integration_in_progress",
    }
    provider.update(overrides)
    return provider


def _registry_v2(providers=None):
    return {
        "schema_version": "2.0.0",
        "policy_revision": "phase_1.3",
        "runtime_compatibility": {
            "status": "supported_v2_legacy_v1",
            "usage": "runtime_config",
            "legacy_loader_schema_version": "1.0.0",
            "reason": "Registry v2 is parsed by the current loader.",
        },
        "selection_policy": {
            "design": "provider_adapter",
            "problem": "daily_stock_classification",
            "positive_label": 1,
            "other_label": 0,
            "target_rule": "next_close > current_close",
            "horizon_trading_sessions": 1,
            "universe_config": "configs/universe.yaml",
            "required_data_type": "historical_securities_market_data",
            "required_interval": "1d",
            "history_target_years": {"minimum": 2, "maximum": 3},
            "required_exchange": None,
            "mandatory_provider_ids": [],
            "selected_provider_id": None,
            "candidate_list_exhaustive": False,
            "require_verified_capabilities": True,
            "require_permitted_access_and_use": True,
            "require_provenance": True,
            "require_data_quality": True,
            "reproducibility": "required_within_provider_permissions",
            "synthetic_data_allowed_for_training_or_acceptance": False,
            "asm_acceptance_requirement": "Historical securities market data from an approved provider.",
        },
        "normalized_contract": {
            "status": "policy_target_pending_runtime_migration",
            "required_fields": [
                "trading_date", "symbol", "instrument_type", "exchange", "open", "high",
                "low", "close", "volume", "currency", "source", "retrieved_at",
                "available_at", "adjustment_policy", "schema_version",
            ],
            "price_series_policy": "separate_raw_adjusted_series",
        },
        "providers": providers or [_provider_v2()],
    }


def test_provider_registry_v2_is_provider_neutral(documents):
    documents[2] = _registry_v2([_provider_v2("arbitrary_provider")])
    config = parse_config_documents(*documents)
    assert [source.provider_id for source in config.sources] == ["arbitrary_provider"]
    assert config.sources[0].role == "candidate"
    assert config.sources[0].integration_status == "integration_in_progress"
    assert config.sources[0].supported_exchanges is None
    assert config.selection_policy.selected_provider_id is None
    assert config.normalized_contract.required_fields[2:4] == ("instrument_type", "exchange")


def test_provider_registry_v2_loads_from_explicit_four_file_directory(tmp_path, documents):
    documents[2] = _registry_v2([_provider_v2("dnse")])
    for name, document in zip(
        ("project.yaml", "universe.yaml", "data_sources.yaml", "validation.yaml"),
        documents, strict=True,
    ):
        (tmp_path / name).write_text(json.dumps(document), encoding="utf-8")
    config = load_config(tmp_path)
    assert config.sources[0].provider_id == "dnse"
    assert config.sources[0].verification_status == "unverified"


@pytest.mark.parametrize("mutations", [
    {"role": "primary"},
    {"capabilities_verified": True},
    {"availability_status": "available"},
    {"integration_status": "verified"},
])
def test_provider_registry_v2_rejects_unjustified_statuses(documents, mutations):
    documents[2] = _registry_v2([_provider_v2(**mutations)])
    with pytest.raises(ConfigurationError):
        parse_config_documents(*documents)


def test_provider_registry_v2_rejects_unknown_selected_provider(documents):
    sources = _registry_v2([_provider_v2()])
    sources["selection_policy"]["selected_provider_id"] = "unknown"
    documents[2] = sources
    with pytest.raises(ConfigurationError, match="unknown provider"):
        parse_config_documents(*documents)


def test_provider_registry_v1_remains_supported(documents):
    config = parse_config_documents(*documents)
    assert config.selection_policy is None
    assert config.sources[0].provider_id == "vietstock"
    assert config.sources[0].role == "primary"


@pytest.mark.parametrize("field,value", [
    ("problem_type", "regression"), ("horizon_sessions", 2),
    ("horizon_sessions", True), ("positive_label", 0), ("other_label", 1),
    ("last_session_policy", "zero"), ("target_rule", "next_close >= current_close"),
    ("python_target", "3.13"), ("schema_version", "2.0.0"),
    ("history_min_years", 1), ("storage_timezone", "local"),
    ("market_timezone", "Definitely/Unknown"),
])
def test_reject_unapproved_problem_semantics(documents, field, value):
    documents[0][field] = value
    with pytest.raises(ConfigurationError) as error:
        parse_config_documents(*documents)
    assert error.value.code == "CONFIG_INVALID"


@pytest.mark.parametrize("mutation", [
    "duplicate_symbol", "lowercase_symbol", "unknown_role", "extra_key",
    "regression_key", "duplicate_provider", "duplicate_priority", "fake_available",
    "missing_provenance", "wrong_primary", "required_secondary", "unknown_policy",
])
def test_reject_unsafe_or_ambiguous_configuration(documents, mutation):
    project, universe, sources, validation = documents
    if mutation == "duplicate_symbol":
        universe["instruments"][1]["ticker"] = "SYN"
    elif mutation == "lowercase_symbol":
        universe["instruments"][0]["ticker"] = "syn"
    elif mutation == "unknown_role":
        universe["instruments"][0]["role"] = "regression_target"
    elif mutation == "extra_key":
        project["model_path"] = "SYNTHETIC_NOT_A_PATH"
    elif mutation == "regression_key":
        del project["target_rule"]
    elif mutation == "duplicate_provider":
        sources["providers"][1]["provider_id"] = "vietstock"
    elif mutation == "duplicate_priority":
        sources["providers"][1]["priority"] = 1
    elif mutation == "fake_available":
        sources["providers"][0]["availability_status"] = "available"
    elif mutation == "missing_provenance":
        sources["providers"][0]["provenance_requirements"] = ["provider_id"]
    elif mutation == "wrong_primary":
        sources["providers"][0]["role"] = "supplementary"
    elif mutation == "required_secondary":
        sources["providers"][1]["required_for_asm"] = True
    elif mutation == "unknown_policy":
        validation["missing_sessions_policy"] = "guess_weekdays"
    with pytest.raises(ConfigurationError):
        parse_config_documents(*documents)


def test_duplicate_json_keys_rejected(tmp_path):
    (tmp_path / "project.yaml").write_text(
        '{"schema_version":"1.0.0","schema_version":"9.0.0"}', encoding="utf-8"
    )
    with pytest.raises(ConfigurationError, match="duplicate key"):
        load_config(tmp_path)


@pytest.mark.parametrize("content", ['{"name": NaN}', '!!python/object:bad {}', '{broken'])
def test_unsafe_or_unsupported_syntax_rejected(tmp_path, content):
    (tmp_path / "project.yaml").write_text(content, encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_config(tmp_path)


def test_missing_config_is_explicit_failure(tmp_path):
    with pytest.raises(ConfigurationError, match="project.yaml"):
        load_config(tmp_path)


@pytest.mark.parametrize("currency", ["vnd", "NOT_A_CURRENCY", "VN", "123"])
def test_config_currency_matches_daily_contract(documents, currency):
    documents[3]["required_currency"] = currency
    with pytest.raises(ConfigurationError, match="required_currency"):
        parse_config_documents(*documents)
