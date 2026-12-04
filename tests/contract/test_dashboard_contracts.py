"""Dashboard presentation against actual shared offline application services."""

import ast
from pathlib import Path

import pytest

from asm_ml.application import create_application_services, public_error
from asm_ml.core.errors import ContractError
from asm_ml.dashboard import (
    health_table, load_dashboard_page, load_dashboard_view, parse_prediction_as_of, prediction_result_table,
)


def test_dashboard_reads_actual_configuration_and_blocked_governance_through_shared_services():
    services = create_application_services()
    before = services.project_status()
    view = load_dashboard_view(services)
    assert len(view.stocks) == 10 and len(view.universe.rows) == 16
    assert len(view.supported_model_ids) == 4
    assert view.supported_horizons == ("1d",)
    assert view.runtime_gate == "BLOCKED" and view.data_readiness == "NOT_READY"
    assert view.phase_1 == "PARTIAL" and view.selected_provider == "None selected"
    assert dict(view.governance.rows)["Phase 2"] == "NO"
    assert view.models.rows == view.evaluations.rows == view.history.rows == ()
    assert all(row["Selected"] == "No" for row in view.providers.records())
    assert services.project_status() == before


def test_dashboard_prediction_projection_and_history_use_central_blocked_result_only():
    services = create_application_services()
    response = services.predict_daily({
        "ticker": "VIC", "model_id": "asm_daily_logistic_regression", "model_version": "1.0.0",
        "run_id": "synthetic-dashboard-request", "prediction_as_of": "2026-01-01T09:00:00+00:00", "horizon": "1d",
    })
    values = dict(prediction_result_table(response).rows)
    assert values["Runtime"] == "BLOCKED" and values["Error code"] == "RUNTIME_GATE_BLOCKED"
    assert values["Prediction"] == values["Probability up"] == "Unavailable"
    view = load_dashboard_view(services)
    assert len(view.history.rows) == 1
    assert view.history.records()[0]["Request ID"] == response["prediction_id"]
    assert view.history.records()[0]["Request status"] == "blocked"
    assert services.prediction_metadata(response["prediction_id"]) == response
    assert view.models.rows == ()


def test_invalid_form_clock_fails_without_history_and_public_error_never_displays_raw_exception():
    services = create_application_services()
    with pytest.raises(ContractError) as error:
        parse_prediction_as_of("2026-01-01T09:00:00")
    assert public_error(error.value)["error"]["code"] == "INVALID_PREDICTION_AS_OF"
    safe = public_error(RuntimeError("private-file-or-provider-payload"))
    assert safe["error"]["code"] == "INTERNAL_ERROR"
    assert "private-file" not in str(safe)
    assert services.prediction_history()["items"] == []


def test_dashboard_source_dependencies_remain_at_central_application_boundary():
    directory = Path(__file__).parents[2] / "src" / "asm_ml" / "dashboard"
    for filename in ("__init__.py", "presentation.py", "streamlit_app.py"):
        tree = ast.parse((directory / filename).read_text(encoding="utf-8"))
        modules = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        assert all(not module.startswith(("asm_ml.forecasting", "asm_ml.registry", "asm_ml.data", "asm_ml.serving"))
                   for module in modules if module)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"open", "eval", "exec", "__import__"}
            if isinstance(node, ast.Attribute):
                assert node.attr not in {"secrets", "file_uploader", "read_csv", "read_parquet", "load_model"}


def test_history_page_browsing_and_selected_details_reach_records_beyond_first_fifty():
    services = create_application_services()
    created = []
    for index in range(53):
        created.append(services.predict_daily({
            "ticker": "VIC", "model_id": "asm_daily_knn", "model_version": "1.0.0",
            "run_id": f"synthetic-dashboard-page-{index}", "prediction_as_of": "2026-01-01T09:00:00+00:00",
        }))
    first = load_dashboard_page(services, "history")
    last = load_dashboard_page(services, "history", page_number=2)
    assert first.total == last.total == 53
    assert len(first.table.rows) == 50 and len(last.table.rows) == 3
    assert (last.first_row, last.last_row, last.page_number, last.page_count) == (51, 53, 2, 2)
    assert last.table.records()[-1]["Request ID"] == created[0]["prediction_id"]
    detail = services.prediction_metadata(last.table.records()[-1]["Request ID"])
    values = dict(prediction_result_table(detail).rows)
    assert values["Run"] == "synthetic-dashboard-page-0"
    assert values["Runtime"] == "BLOCKED" and values["Probability up"] == "Unavailable"
    assert services.prediction_history()["total"] == 53


def test_monitoring_liveness_ok_does_not_change_not_ready_or_blocked_governance():
    services = create_application_services()
    before = services.project_status()
    assert dict(health_table(services.health()).rows)["Application liveness"] == "ok"
    for section in ("models", "evaluations", "history"):
        page = load_dashboard_page(services, section)
        assert page.total == 0 and page.table.rows == ()
    assert services.project_status() == before
    assert before["runtime_gate"] == "BLOCKED" and before["data_readiness"] == "NOT_READY"
