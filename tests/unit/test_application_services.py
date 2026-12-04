"""Interface use cases over config metadata and isolated synthetic candidates."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import builtins
import json

import pytest

from asm_ml.application import ApplicationServices, create_application_services, http_status, public_error, parse_prediction_as_of
from asm_ml.config import load_config
from asm_ml.core.errors import ContractError
from asm_ml.registry import CandidateRegistry


def payload(**changes):
    request = {"ticker": "VIC", "model_id": "asm_daily_decision_tree", "model_version": "1.0.0",
               "run_id": "interface-test", "prediction_as_of": "2026-12-03T09:00:00+00:00", "horizon": "1d"}
    request.update(changes)
    return request


def complete(coroutine):
    """The bounded application facade has no suspending I/O or timer work."""
    try:
        coroutine.send(None)
    except StopIteration as result:
        return result.value
    finally:
        coroutine.close()
    pytest.fail("Application metadata operations unexpectedly suspended")


def assert_code(expected, operation):
    with pytest.raises(ContractError) as error:
        operation()
    assert error.value.code == expected


@pytest.fixture
def config():
    return load_config(Path(__file__).parents[2] / "configs")


@pytest.fixture
def services(config):
    return ApplicationServices(config)


def test_health_does_not_imply_inference_or_data_readiness(services):
    assert services.health() == {"status": "ok", "service": "asm-ml", "schema_version": "1.0.0"}
    status = services.project_status()
    assert status["data_readiness"] == "NOT_READY"
    assert status["phase_1"] == "PARTIAL" and status["phase_2"] == "NO"
    assert status["provider_permission"] == "NEEDS_PROVIDER_CONFIRMATION"
    assert status["selected_provider_id"] is None
    assert status["runtime_gate"] == "BLOCKED" and status["real_readiness_eligible"] is False
    assert len(status["supported_model_ids"]) == 4
    assert status["supported_horizons"] == ["1d"]
    assert services.data_readiness()["real_dataset_acceptance"] == "NOT_VERIFIABLE"


def test_universe_and_provider_metadata_do_not_expose_sensitive_configuration(services):
    universe = services.universe()
    assert len(universe["stocks"]) == 10 and len(universe["market_indices"]) == 6
    assert sum(item["role"] == "prediction_target" for item in universe["instruments"]) == 10
    providers = services.provider_status()
    assert providers["permission_status"] == "NEEDS_PROVIDER_CONFIRMATION"
    assert all(not item["selected"] for item in providers["providers"])
    assert providers["selected_provider_id"] is None
    serialized = json.dumps(providers)
    assert all(name not in serialized for name in ("required_environment_variables", "credential_mode", "permission_evidence_ref"))


def test_empty_catalog_is_honest_and_does_not_generate_demo_candidates(services):
    for result in (services.model_registry(), services.evaluation_reports()):
        assert result["items"] == [] and result["total"] == 0
        assert result["evidence_class"] == "synthetic" and result["real_readiness_eligible"] is False


def test_stock_details_follow_configured_target_universe_without_market_data(services):
    for ticker in services.universe()["stocks"]:
        expected = {"symbol": ticker, "role": "prediction_target", "horizon": "1d",
                    "evidence_class": "configuration", "real_readiness_eligible": False}
        assert services.stock_metadata(ticker) == expected
        assert complete(services.invoke("stock_metadata", {"ticker": ticker})) == expected
    for ticker in ("AAA", "VNINDEX"):
        assert_code("STOCK_NOT_FOUND", lambda: services.stock_metadata(ticker))
    assert http_status(ContractError("STOCK_NOT_FOUND", "private")) == 404
    assert services.prediction_history()["total"] == 0


@pytest.mark.parametrize("value", [None, True, 123, "", "vic", "../VIC", "A" * 17])
def test_stock_details_reject_non_symbol_inputs(services, value):
    assert_code("INVALID_REQUEST", lambda: services.stock_metadata(value))


@pytest.mark.parametrize("value", [None, True, 123, "", "../model", "model.pkl", "x" * 129])
def test_model_details_reject_paths_and_unbounded_identifiers(services, value):
    assert_code("INVALID_REQUEST", lambda: services.model_metadata(value))


def test_detail_operations_require_exact_argument_names_and_known_registrations(services):
    assert_code("MODEL_NOT_REGISTERED", lambda: services.model_metadata("unknown-registration"))
    for operation, arguments in (("stock_metadata", {}), ("model_metadata", {}),
                                 ("stock_metadata", {"ticker": "VIC", "provider": "fallback"}),
                                 ("model_metadata", {"model_id": "asm_daily_knn"})):
        assert_code("INVALID_REQUEST", lambda: complete(services.invoke(operation, arguments)))


def test_prediction_request_history_metadata_and_mutation_isolation(services):
    result = services.predict_daily(payload())
    assert result["status"] == "blocked" and result["runtime_gate"] == "BLOCKED"
    assert result["error"]["code"] == "RUNTIME_GATE_BLOCKED"
    assert result["probability_up"] is result["prediction"] is None
    assert result["record_kind"] == "blocked_prediction_request"
    assert result["evidence_class"] == "metadata_only"
    identifier = result["prediction_id"]
    result["error"]["code"] = "changed"
    assert services.prediction_metadata(identifier)["error"]["code"] == "RUNTIME_GATE_BLOCKED"
    history = services.prediction_history()
    assert history["total"] == 1 and history["items"][0]["prediction_id"] == identifier
    history["items"][0]["error"]["code"] = "changed"
    assert services.prediction_metadata(identifier)["error"]["code"] == "RUNTIME_GATE_BLOCKED"


def test_batch_is_validated_atomically_and_preserves_request_order(services):
    assert_code("INVALID_PREDICTION_STOCK", lambda: services.predict_batch({"requests": [payload(), payload(ticker="VNINDEX")]}))
    assert services.prediction_history()["total"] == 0
    batch = services.predict_batch({"requests": [payload(ticker="VIC"), payload(ticker="HPG")]})
    assert [item["ticker"] for item in batch["items"]] == ["VIC", "HPG"]
    assert batch["status"] == "blocked" and batch["total"] == 2
    assert len({item["prediction_id"] for item in batch["items"]}) == 2
    assert services.prediction_history()["total"] == 2


@pytest.mark.parametrize("value", [None, {}, {"requests": []}, {"requests": [payload()] * 11},
                                  {"requests": [payload()], "provider": "fallback"}, {"requests": "path.csv"}])
def test_batch_rejects_unbounded_untyped_and_unknown_fields(services, value):
    assert_code("INVALID_BATCH_REQUEST", lambda: services.predict_batch(value))


@pytest.mark.parametrize("changes,code", [
    ({"ticker": "VNINDEX"}, "INVALID_PREDICTION_STOCK"), ({"ticker": "../HPG"}, "INVALID_PREDICTION_STOCK"),
    ({"model_id": "C:/artifact.pkl"}, "INVALID_PREDICTION_MODEL"), ({"run_id": "../run"}, "INVALID_PREDICTION_IDENTITY"),
    ({"model_version": True}, "INVALID_PREDICTION_IDENTITY"), ({"horizon": "5m"}, "UNSUPPORTED_PREDICTION_CONTRACT"),
    ({"prediction_as_of": "2026-12-03T09:00:00"}, "INVALID_PREDICTION_AS_OF"),
    ({"prediction_as_of": datetime(2026, 1, 1, tzinfo=timezone.utc)}, "INVALID_PREDICTION_AS_OF"),
    ({"prediction_as_of": "x" * 100}, "INVALID_PREDICTION_AS_OF"), ({"provider": "fallback"}, "INVALID_REQUEST"),
    ({"artifact_path": "not-a-file"}, "INVALID_REQUEST"),
])
def test_prediction_boundary_preserves_governance_and_rejects_injections(services, changes, code):
    assert_code(code, lambda: services.predict_daily(payload(**changes)))
    assert services.prediction_history()["total"] == 0


def test_omitted_horizon_defaults_daily_but_required_fields_are_never_inferred(services):
    request = payload()
    request.pop("horizon")
    assert services.predict_daily(request)["horizon"] == "1d"
    request.pop("prediction_as_of")
    assert_code("INVALID_REQUEST", lambda: services.predict_daily(request))


@pytest.mark.parametrize("stamp", ["2026-12-03T09:00:00+07:00", "2026-12-03t09:00:00z",
                                  "2026-12-03T09:00:00.123456Z", "2026-12-03T09:00:00-00:00"])
def test_shared_clock_parser_accepts_rfc3339_without_changing_instant(services, stamp):
    instant = parse_prediction_as_of(stamp)
    response = services.predict_daily(payload(prediction_as_of=stamp))
    assert datetime.fromisoformat(response["prediction_as_of"]) == instant
    assert response["runtime_gate"] == "BLOCKED"


@pytest.mark.parametrize("stamp", ["20261203T090000Z", "2026-W49-4T09:00:00Z",
    "2026-12-03 09:00:00+00:00", "2026-12-03T09:00+00:00", "2026-12-03T09:00:00+07:00:01",
    "2026-12-03T09:00:00+24:00", "2026-12-03T09:00:00+07:99", "2026-12-03T09:00:00.1234567Z",
    "2026-02-30T09:00:00Z", "2026-12-03T24:00:00Z"])
def test_non_rfc3339_clocks_fail_before_history_side_effects(services, stamp):
    assert_code("INVALID_PREDICTION_AS_OF", lambda: services.predict_daily(payload(prediction_as_of=stamp)))
    assert services.prediction_history()["total"] == 0


@pytest.mark.parametrize("limit,offset", [(True, 0), (0, 0), (101, 0), (10, -1), (10, 1_000_001), (1.0, 0)])
def test_all_metadata_pages_have_bounded_plain_integer_pagination(services, limit, offset):
    for operation in (services.model_registry, services.evaluation_reports, services.prediction_history):
        assert_code("INVALID_PAGINATION", lambda: operation(limit=limit, offset=offset))


def test_bounded_ephemeral_history_evicts_oldest_without_disk(config):
    services = ApplicationServices(config, history_capacity=2)
    first = services.predict_daily(payload())
    second = services.predict_daily(payload(ticker="VHM"))
    third = services.predict_daily(payload(ticker="HPG"))
    assert services.prediction_history()["total"] == 2
    assert [item["prediction_id"] for item in services.prediction_history()["items"]] == [third["prediction_id"], second["prediction_id"]]
    assert_code("PREDICTION_NOT_FOUND", lambda: services.prediction_metadata(first["prediction_id"]))
    assert_code("INVALID_REQUEST", lambda: services.prediction_metadata("../../metadata"))


def test_shared_use_cases_perform_no_file_or_provider_access_after_explicit_config(services, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Interfaces must not read data, credentials or external sources")
    monkeypatch.setattr(builtins, "open", forbidden)
    for operation in (services.health, services.project_status, services.data_readiness,
                      services.universe, services.provider_status, services.model_registry, services.evaluation_reports):
        json.dumps(operation(), allow_nan=False)
    json.dumps(services.predict_daily(payload()), allow_nan=False)


def test_application_rejects_selected_provider_instead_of_claiming_governance(config):
    changed = replace(config, selection_policy=replace(config.selection_policy, selected_provider_id="dnse_vn_market_data"))
    assert_code("GOVERNANCE_CONFIGURATION_MISMATCH", lambda: ApplicationServices(changed))
    assert_code("INVALID_REQUEST", lambda: ApplicationServices(config, history_capacity=True))
    assert_code("INVALID_REQUEST", lambda: ApplicationServices(config, registry=object()))


def test_default_factory_reads_only_the_existing_explicit_configuration():
    assert create_application_services().project_status()["runtime_gate"] == "BLOCKED"


def test_async_facade_dispatches_the_same_operations_and_denies_unknown_methods(services):
    assert complete(services.invoke("project_status")) == services.project_status()
    assert complete(services.invoke("model_registry", {"limit": 1}))["limit"] == 1
    result = complete(services.invoke("predict_daily", payload()))
    assert complete(services.invoke("prediction_metadata", {"prediction_id": result["prediction_id"]})) == result
    assert_code("INVALID_REQUEST", lambda: complete(services.invoke("__dict__")))
    assert_code("INVALID_REQUEST", lambda: complete(services.invoke("health", {"path": "no-file"})))
    assert_code("INVALID_REQUEST", lambda: complete(services.invoke("prediction_metadata", {})))


@pytest.mark.parametrize("error,status,code", [(ContractError("MODEL_TIMEOUT", "private-path"), 504, "MODEL_TIMEOUT"),
                                            (ContractError("MODEL_UNAVAILABLE", "private-token"), 503, "MODEL_UNAVAILABLE"),
                                            (ContractError("UNKNOWN_PROVIDER_SECRET", "private"), 500, "INTERNAL_ERROR"),
                                            (RuntimeError("sensitive-payload"), 500, "INTERNAL_ERROR")])
def test_error_projection_uses_only_safe_allowlisted_messages(error, status, code):
    result = public_error(error)
    assert result["error"]["code"] == code and http_status(error) == status
    assert all(value not in json.dumps(result) for value in ("private", "sensitive"))


def test_populated_catalog_and_metrics_are_projected_without_estimator_or_source_details(config):
    from asm_ml.forecasting import ModelKind, fit_daily_candidate, evaluate_prediction_batch
    from unit.test_daily_training import synthetic_dataset

    data = synthetic_dataset()
    candidate = fit_daily_candidate(data.train, ModelKind.DECISION_TREE, run_id="application-candidate")
    report = evaluate_prediction_batch(candidate.predict(data.validation))
    registry = CandidateRegistry()
    registry.register(candidate, report, registration_id="application-registration",
                      registered_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    services = ApplicationServices(config, registry)
    model = services.model_registry()["items"][0]
    metrics = services.evaluation_reports()["items"][0]
    assert services.model_metadata("application-registration") == model
    assert complete(services.invoke("model_metadata", {"registration_id": "application-registration"})) == model
    detail = services.model_metadata("application-registration")
    detail["acceptance_status"] = "modified-client-copy"
    assert services.model_metadata("application-registration")["acceptance_status"] == "OFFLINE_CANDIDATE"
    assert model["acceptance_status"] == "OFFLINE_CANDIDATE" and model["evidence_class"] == "synthetic"
    assert metrics["sample_count"] == len(data.validation.samples)
    assert metrics["partition_role"] == "validation"
    assert set(item["symbol"] for item in metrics["by_symbol"]) == {"VIC", "VHM"}
    assert metrics["accuracy"] == report.overall.accuracy
    serialized = json.dumps((model, metrics), allow_nan=False)
    assert all(name not in serialized for name in ("train_keys", "source_provenance", "series_identities", "_pipeline"))
    assert services.project_status()["runtime_gate"] == "BLOCKED"
