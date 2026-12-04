"""MCP application contracts: real shared services, synthetic metadata only."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from asm_ml.application import ApplicationServices, create_application_services
from asm_ml.mcp import MCPToolDispatcher, tool_specifications
from unit.test_mcp_tools import daily_payload, run_async


@pytest.mark.parametrize("operation", ["project_status", "data_readiness", "universe", "provider_status",
                                        "model_registry", "evaluation_reports", "prediction_history"])
def test_metadata_tools_execute_real_shared_application_services(operation):
    services = create_application_services()
    result = run_async(MCPToolDispatcher(services).call(operation))
    assert result["status"] == "success" and result["error"] is None
    assert isinstance(result["data"], dict)
    json.dumps(result, allow_nan=False)
    if operation == "project_status":
        assert result["data"]["data_readiness"] == "NOT_READY"
        assert result["data"]["phase_1"] == "PARTIAL" and result["data"]["phase_2"] == "NO"
        assert result["data"]["selected_provider_id"] is None
        assert result["data"]["runtime_gate"] == "BLOCKED"
    elif operation == "data_readiness":
        assert result["data"]["status"] == "NOT_READY"
        assert result["data"]["real_dataset_acceptance"] == "NOT_VERIFIABLE"
    elif operation == "universe":
        assert len(result["data"]["stocks"]) == 10
        assert len(result["data"]["market_indices"]) == 6
    elif operation == "provider_status":
        assert result["data"]["selected_provider_id"] is None
        assert all(provider["selected"] is False for provider in result["data"]["providers"])
    else:
        assert result["data"]["items"] == []


def test_daily_prediction_batch_and_metadata_use_one_governed_history_service():
    services = create_application_services()
    dispatcher = MCPToolDispatcher(services)
    first = run_async(dispatcher.call("predict_daily", daily_payload()))
    assert first["status"] == "blocked"
    assert first["error"]["code"] == "RUNTIME_GATE_BLOCKED"
    assert first["data"]["prediction"] is None and first["data"]["probability_up"] is None
    identifier = first["data"]["prediction_id"]
    metadata = run_async(dispatcher.call("prediction_metadata", {"prediction_id": identifier}))
    assert metadata["status"] == "success" and metadata["data"] == first["data"]
    assert metadata["data"]["status"] == "blocked"  # Metadata lookup does not become a forecast.
    batch = run_async(dispatcher.call("predict_batch", {"requests": [daily_payload(ticker="HPG"), daily_payload(ticker="VCB")]}))
    assert batch["status"] == "blocked"
    assert batch["data"]["total"] == 2
    assert all(item["probability_up"] is None and item["runtime_gate"] == "BLOCKED" for item in batch["data"]["items"])
    history = run_async(dispatcher.call("prediction_history", {"limit": 2, "offset": 0}))
    assert history["data"]["total"] == 3 and len(history["data"]["items"]) == 2
    assert services.project_status()["runtime_gate"] == "BLOCKED"


@pytest.mark.parametrize("changes,code", [({"ticker": "AAA"}, "INVALID_PREDICTION_STOCK"),
    ({"model_id": "unsupported_model"}, "INVALID_PREDICTION_MODEL"),
    ({"model_version": "99999.1.0"}, "INVALID_TOOL_ARGUMENTS")])
def test_domain_validation_is_shared_and_invalid_requests_create_no_history(changes, code):
    services = create_application_services()
    result = run_async(MCPToolDispatcher(services).call("predict_daily", daily_payload(**changes)))
    assert result["error"]["code"] == code and result["data"] is None
    assert services.prediction_history()["total"] == 0


def test_invalid_batch_never_records_a_partial_prediction_request():
    services = create_application_services()
    result = run_async(MCPToolDispatcher(services).call("predict_batch", {
        "requests": [daily_payload(), daily_payload(ticker="AAA")]}))
    assert result["status"] == "error" and result["error"]["code"] == "INVALID_PREDICTION_STOCK"
    assert services.prediction_history()["total"] == 0


def test_unknown_prediction_metadata_is_a_safe_service_error():
    dispatcher = MCPToolDispatcher(create_application_services())
    result = run_async(dispatcher.call("prediction_metadata", {"prediction_id": "pred_" + "0" * 32}))
    assert result["error"]["code"] == "PREDICTION_NOT_FOUND"
    assert result["data"] is None


def test_discovery_exposes_only_service_operations_with_explicit_input_and_output_contracts():
    specs = {spec["name"]: spec for spec in tool_specifications()}
    assert set(specs) == {"project_status", "data_readiness", "universe", "provider_status", "model_registry",
                          "stock_metadata", "model_metadata", "evaluation_reports", "predict_daily", "predict_batch",
                          "prediction_history", "prediction_metadata"}
    for spec in specs.values():
        assert set(spec["output_schema"]["required"]) == {"status", "data", "error", "request_id"}
        assert spec["input_schema"]["additionalProperties"] is False
    assert specs["predict_batch"]["input_schema"]["properties"]["requests"]["maxItems"] == 10
    assert specs["model_registry"]["input_schema"]["properties"]["limit"]["maximum"] == 100


def test_stock_metadata_uses_shared_configuration_without_implying_market_readiness():
    services = create_application_services()
    result = run_async(MCPToolDispatcher(services).call("stock_metadata", {"ticker": "VIC"}))
    assert result["status"] == "success"
    assert result["data"] == services.stock_metadata("VIC")
    assert result["data"]["real_readiness_eligible"] is False
    assert services.project_status()["runtime_gate"] == "BLOCKED"


@pytest.mark.parametrize("operation,args,code", [
    ("stock_metadata", {"ticker": "AAA"}, "STOCK_NOT_FOUND"),
    ("stock_metadata", {"ticker": "VNINDEX"}, "STOCK_NOT_FOUND"),
    ("model_metadata", {"registration_id": "missing_candidate"}, "MODEL_NOT_REGISTERED"),
])
def test_detail_tools_preserve_shared_not_found_errors(operation, args, code):
    result = run_async(MCPToolDispatcher(create_application_services()).call(operation, args))
    assert result["status"] == "error" and result["data"] is None
    assert result["error"]["code"] == code


def test_denied_prediction_cannot_record_history_through_real_shared_services():
    services = create_application_services()
    dispatcher = MCPToolDispatcher(services, authorize=lambda name, permission: permission == "READ_METADATA")
    denied = run_async(dispatcher.call("predict_batch", {"requests": [daily_payload()]}))
    assert denied["error"]["code"] == "TOOL_PERMISSION_DENIED"
    history = run_async(dispatcher.call("prediction_history"))
    assert history["status"] == "success" and history["data"]["total"] == 0


def test_model_detail_tool_resolves_the_same_synthetic_catalog_identifier():
    from asm_ml.config import load_config
    from asm_ml.forecasting import ModelKind, evaluate_prediction_batch, fit_daily_candidate
    from asm_ml.registry import CandidateRegistry
    from unit.test_daily_training import synthetic_dataset

    dataset = synthetic_dataset()
    candidate = fit_daily_candidate(dataset.train, ModelKind.DECISION_TREE, run_id="mcp-candidate")
    report = evaluate_prediction_batch(candidate.predict(dataset.validation))
    registry = CandidateRegistry()
    registry.register(candidate, report, registration_id="mcp-registration",
                      registered_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    services = ApplicationServices(load_config(Path(__file__).parents[2] / "configs"), registry)
    dispatcher = MCPToolDispatcher(services)
    listing = run_async(dispatcher.call("model_registry"))
    detail = run_async(dispatcher.call("model_metadata", {"registration_id": "mcp-registration"}))
    assert detail["status"] == "success" and detail["error"] is None
    assert detail["data"] == listing["data"]["items"][0]
    assert detail["data"]["acceptance_status"] == "OFFLINE_CANDIDATE"
    assert detail["data"]["evidence_class"] == "synthetic"
    assert all(name not in json.dumps(detail) for name in ("_pipeline", "train_keys", "source_provenance"))
    assert services.project_status()["runtime_gate"] == "BLOCKED"
