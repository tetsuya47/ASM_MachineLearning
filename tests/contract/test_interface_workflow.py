"""Cross-interface use cases with actual application services, without transports.

MCP here is the application dispatcher; these tests do not substitute for the
pending real SDK, HTTP or Streamlit runtime checks. All candidates are synthetic.
"""

from datetime import datetime, timezone
from pathlib import Path

from asm_ml.application import ApplicationServices, create_application_services
from asm_ml.config import load_config
from asm_ml.dashboard import load_dashboard_page, load_dashboard_view, prediction_result_table
from asm_ml.mcp import MCPToolDispatcher
from interface_test_helpers import run_async
from unit.test_application_services import payload


def test_mcp_requests_and_dashboard_browse_the_same_bounded_history():
    services = ApplicationServices(load_config(Path(__file__).parents[2] / "configs"), history_capacity=3)
    dispatcher = MCPToolDispatcher(services)
    first = run_async(dispatcher.call("predict_daily", payload()))
    batch = run_async(dispatcher.call("predict_batch", {"requests": [payload(ticker="HPG"), payload(ticker="VCB")]}))
    assert first["status"] == batch["status"] == "blocked"
    first_page = load_dashboard_page(services, "history", page_size=2)
    second_page = load_dashboard_page(services, "history", page_number=2, page_size=2)
    assert first_page.total == second_page.total == 3
    assert [row["Stock"] for row in first_page.table.records()] == ["VCB", "HPG"]
    assert second_page.table.records()[0]["Request ID"] == first["data"]["prediction_id"]
    detail = run_async(dispatcher.call("prediction_metadata", {"prediction_id": first["data"]["prediction_id"]}))
    displayed = dict(prediction_result_table(detail["data"]).rows)
    assert displayed["Runtime"] == "BLOCKED" and displayed["Probability up"] == "Unavailable"
    services.predict_daily(payload(ticker="VHM"))
    expired = run_async(dispatcher.call("prediction_metadata", {"prediction_id": first["data"]["prediction_id"]}))
    assert expired["error"]["code"] == "PREDICTION_NOT_FOUND"
    current = load_dashboard_page(services, "history", page_size=2)
    assert current.total == 3 and current.table.records()[0]["Stock"] == "VHM"


def test_synthetic_catalog_details_and_metrics_share_identity_across_interfaces():
    from asm_ml.forecasting import ModelKind, fit_daily_candidate, evaluate_prediction_batch
    from asm_ml.registry import CandidateRegistry
    from unit.test_daily_training import synthetic_dataset

    dataset = synthetic_dataset()
    candidate = fit_daily_candidate(dataset.train, ModelKind.DECISION_TREE, run_id="interface-workflow")
    report = evaluate_prediction_batch(candidate.predict(dataset.validation))
    registry = CandidateRegistry()
    registry.register(candidate, report, registration_id="interface-workflow-registration",
                      registered_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    services = ApplicationServices(load_config(Path(__file__).parents[2] / "configs"), registry)
    before = services.project_status()
    dispatcher = MCPToolDispatcher(services)
    listing = run_async(dispatcher.call("model_registry"))["data"]["items"][0]
    detail = run_async(dispatcher.call("model_metadata", {"registration_id": listing["registration_id"]}))
    assert detail["status"] == "success" and detail["data"] == listing
    metrics = run_async(dispatcher.call("evaluation_reports"))["data"]["items"][0]
    dashboard = load_dashboard_view(services)
    assert dashboard.models.records()[0]["Run"] == listing["run_id"] == metrics["run_id"]
    assert metrics["sample_count"] == len(dataset.validation.samples)
    assert dashboard.evaluations.records()[0]["Samples"] == str(metrics["sample_count"])
    assert dashboard.models.records()[0]["Acceptance"] == "OFFLINE_CANDIDATE"
    assert services.project_status() == before and before["runtime_gate"] == "BLOCKED"


def test_host_permission_denial_leaves_dashboard_and_shared_history_unchanged():
    services = create_application_services()
    events = []
    dispatcher = MCPToolDispatcher(services, authorize=lambda name, permission: permission == "READ_METADATA",
                                   audit_sink=events.append)
    assert run_async(dispatcher.call("stock_metadata", {"ticker": "VIC"}))["status"] == "success"
    denied = run_async(dispatcher.call("predict_daily", payload()))
    assert denied["error"]["code"] == "TOOL_PERMISSION_DENIED" and denied["data"] is None
    assert events[-1].outcome == "denied"
    assert load_dashboard_page(services, "history").total == 0
    assert load_dashboard_view(services).runtime_gate == "BLOCKED"
