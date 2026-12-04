"""Pure view-model checks; these tests do not simulate Streamlit execution."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.dashboard import (
    MetadataPage, TableView, build_dashboard_view, health_table, history_table, load_dashboard_page,
    parse_prediction_as_of, prediction_result_table,
)


def _documents():
    status = {"runtime_gate": "BLOCKED", "data_readiness": "NOT_READY", "phase_1": "PARTIAL", "phase_2": "NO",
              "selected_provider_id": None, "provider_permission": "NEEDS_PROVIDER_CONFIRMATION",
              "real_readiness_eligible": False, "evidence_class": "metadata_only",
              "supported_model_ids": ["asm_daily_logistic_regression", "asm_daily_knn", "asm_daily_decision_tree", "asm_daily_random_forest"],
              "supported_horizons": ["1d"]}
    readiness = {**status, "real_dataset_acceptance": "NOT_VERIFIABLE", "blockers": ["PROVIDER_PERMISSION_UNCONFIRMED"]}
    universe = {"stocks": ["VIC", "HPG"], "market_indices": ["VNINDEX"], "horizon": "1d",
                "instruments": [{"symbol": "VIC", "role": "prediction_target"}, {"symbol": "HPG", "role": "prediction_target"},
                                {"symbol": "VNINDEX", "role": "market_context"}]}
    providers = {"providers": [{"provider_id": "synthetic-configured-source", "provider_name": "Synthetic configured source",
                                "permission_status": "unverified", "verification_status": "unverified",
                                "integration_status": "not_started", "availability_status": "unknown",
                                "access_status": "unknown", "selected": False}]}
    empty = {"items": [], "total": 0, "limit": 50, "offset": 0, "evidence_class": "metadata_only"}
    return dict(status=status, readiness=readiness, universe=universe, providers=providers,
                models=dict(empty), evaluations=dict(empty), history=dict(empty))


def test_overview_preserves_governance_universe_roles_and_unselected_provider():
    view = build_dashboard_view(**_documents())
    assert view.runtime_gate == "BLOCKED" and view.data_readiness == "NOT_READY" and view.phase_1 == "PARTIAL"
    assert view.selected_provider == "None selected"
    assert dict(view.governance.rows)["Phase 2"] == "NO"
    assert dict(view.governance.rows)["Real readiness eligible"] == "No"
    assert dict(view.readiness.rows)["Dataset acceptance"] == "NOT_VERIFIABLE"
    assert dict(view.readiness.rows)["Blocker 1"] == "PROVIDER_PERMISSION_UNCONFIRMED"
    assert view.universe.rows[-1] == ("VNINDEX", "market_context")
    assert view.providers.records()[0]["Selected"] == "No"
    assert view.supported_horizons == ("1d",)


def test_empty_catalog_evaluations_and_history_do_not_create_demo_rows():
    view = build_dashboard_view(**_documents())
    assert view.models.rows == view.evaluations.rows == view.history.rows == ()
    assert "No offline candidate" in view.models.empty_message
    assert "No synthetic evaluation" in view.evaluations.empty_message
    assert "No Daily requests" in view.history.empty_message


def test_synthetic_model_metrics_keep_identity_and_undefined_auc_unavailable():
    docs = _documents()
    base = {"model_id": "asm_daily_knn", "model_version": "1.0.0", "run_id": "synthetic-ui-test",
            "acceptance_status": "OFFLINE_CANDIDATE", "feature_version": "daily-technical-v1",
            "registered_at": "2026-01-01T00:00:00+00:00", "evidence_class": "synthetic"}
    docs["models"] = {"items": [base]}
    docs["evaluations"] = {"items": [{**base, "partition_role": "validation", "sample_count": 4,
                                       "accuracy": 0.75, "precision": 0.75, "recall": 1.0, "f1": 6 / 7,
                                       "roc_auc": None, "brier_score": 0.125}]}
    view = build_dashboard_view(**docs)
    assert view.models.records()[0]["Acceptance"] == "OFFLINE_CANDIDATE"
    metrics = view.evaluations.records()[0]
    assert metrics["Evidence"] == "synthetic" and metrics["Accuracy"] == "0.75"
    assert metrics["ROC-AUC"] == "Unavailable" and metrics["Samples"] == "4"


def test_blocked_request_result_and_history_never_fabricate_probability():
    result = {"prediction_id": "synthetic-request-1", "ticker": "VIC", "model_id": "asm_daily_knn",
              "model_version": "1.0.0", "run_id": "synthetic-ui-test", "horizon": "1d",
              "prediction_as_of": "2026-01-01T09:00:00+00:00", "status": "blocked", "runtime_gate": "BLOCKED",
              "error": {"code": "RUNTIME_GATE_BLOCKED", "message": "The runtime is blocked."},
              "prediction": None, "probability_up": None, "evidence_class": "metadata_only"}
    table = prediction_result_table(result)
    values = dict(table.rows)
    assert values["Prediction"] == values["Probability up"] == "Unavailable"
    assert values["Runtime"] == "BLOCKED" and values["Error code"] == "RUNTIME_GATE_BLOCKED"
    assert values["Model version"] == "1.0.0" and values["Reason"] == "The runtime is blocked."
    records = history_table({"items": [result]}).records()
    assert records[0]["Request status"] == "blocked"
    assert "Probability up" not in records[0]


def test_views_freeze_lists_and_return_fresh_table_records():
    columns, rows = ["State"], [["BLOCKED"]]
    table = TableView(columns, rows, "No rows.")
    columns[0] = "Changed"
    rows[0][0] = "READY"
    assert table.columns == ("State",) and table.rows == (("BLOCKED",),)
    records = table.records()
    records[0]["State"] = "READY"
    assert table.rows == (("BLOCKED",),)
    with pytest.raises(FrozenInstanceError):
        table.rows = ()
    docs = _documents()
    view = build_dashboard_view(**docs)
    docs["status"]["supported_model_ids"].clear()
    assert len(view.supported_model_ids) == 4


@pytest.mark.parametrize("value,expected", [
    ("2026-01-01T09:00:00+00:00", datetime(2026, 1, 1, 9, tzinfo=timezone.utc)),
    ("2026-01-01T16:00:00+07:00", datetime(2026, 1, 1, 9, tzinfo=timezone.utc)),
    ("2026-01-01T09:00:00Z", datetime(2026, 1, 1, 9, tzinfo=timezone.utc)),
])
def test_cutoff_parser_preserves_explicit_timestamp_and_offset(value, expected):
    assert parse_prediction_as_of(value) == expected


@pytest.mark.parametrize("value", [None, "", "today", "2026-01-01", "2026-01-01T09:00:00", "x" * 65, 123])
def test_cutoff_parser_never_invents_clock_or_timezone(value):
    with pytest.raises(ContractError) as error:
        parse_prediction_as_of(value)
    assert error.value.code == "INVALID_PREDICTION_AS_OF"


@pytest.mark.parametrize("field,value", [
    ("columns", []), ("columns", ["Repeated", "Repeated"]),
    ("rows", [["one", "two"]]), ("rows", [[None]]), ("rows", [["x" * 2049]]),
    ("rows", [["value"]] * 101), ("rows", "rows"),
])
def test_table_contract_rejects_unbounded_or_inconsistent_reconstruction(field, value):
    values = dict(columns=("Value",), rows=(("value",),), empty_message="No rows.")
    values[field] = value
    with pytest.raises(ContractError) as error:
        TableView(**values)
    assert error.value.code == "INVALID_DASHBOARD_INPUT"


@pytest.mark.parametrize("field,value", [("models", {"items": [None]}), ("history", {"items": [{}] * 101}),
                                         ("evaluations", {"items": [{"accuracy": float("nan")}]})])
def test_malformed_service_payload_is_rejected_without_printing_raw_values(field, value):
    docs = _documents()
    docs[field] = value
    with pytest.raises(ContractError) as error:
        build_dashboard_view(**docs)
    assert error.value.code == "INVALID_DASHBOARD_INPUT"


def test_view_contract_rejects_intraday_option_and_missing_service_envelopes():
    view = build_dashboard_view(**_documents())
    with pytest.raises(ContractError):
        replace(view, supported_horizons=("5m",))
    with pytest.raises(ContractError):
        history_table({"items": "history.csv"})


def test_streamlit_entry_module_import_is_lazy_and_missing_runtime_is_explicit(monkeypatch):
    import builtins
    from asm_ml.dashboard import streamlit_app
    original = builtins.__import__

    def without_streamlit(name, *args, **kwargs):
        if name == "streamlit":
            raise ModuleNotFoundError("Synthetic missing optional dependency")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_streamlit)
    with pytest.raises(ContractError) as error:
        streamlit_app.main()
    assert error.value.code == "DASHBOARD_DEPENDENCY_UNAVAILABLE"


def test_metadata_pages_preserve_total_and_partial_last_page_without_filling_missing_rows():
    table = history_table({"items": [{"prediction_id": f"request-{index}"} for index in range(3)]})
    page = MetadataPage(table, total=53, limit=25, offset=50)
    assert (page.page_number, page.page_count, page.first_row, page.last_row) == (3, 3, 51, 53)
    empty = MetadataPage(history_table({"items": []}), total=0, limit=50, offset=0)
    assert (empty.page_number, empty.page_count, empty.first_row, empty.last_row) == (1, 1, 0, 0)


@pytest.mark.parametrize("change", [
    {"total": True}, {"total": -1}, {"total": 1_000_001}, {"limit": True}, {"limit": 0},
    {"limit": 101}, {"offset": True}, {"offset": -1}, {"offset": 1}, {"offset": 1_000_001},
    {"total": 2}, {"table": None},
])
def test_page_contract_rejects_invalid_bounds_and_counts(change):
    values = dict(table=history_table({"items": [{}]}), total=1, limit=50, offset=0)
    values.update(change)
    with pytest.raises(ContractError) as error:
        MetadataPage(**values)
    assert error.value.code == "INVALID_DASHBOARD_INPUT"


@pytest.mark.parametrize("section,arguments", [
    ("history", {"page_number": True}), ("models", {"page_number": 0}),
    ("evaluations", {"page_size": False}), ("history", {"page_size": 101}),
    ("history", {"page_number": 1_000_002}), ("history", {"page_number": 1_000_001, "page_size": 100}),
    ("predict_daily", {}), ("../history", {}), ([], {}),
])
def test_page_loader_rejects_unsupported_operation_and_bounds_before_service_call(section, arguments):
    class UnexpectedServices:
        def __getattr__(self, name):
            pytest.fail("Invalid UI page arguments must not reach application services")

    with pytest.raises(ContractError) as error:
        load_dashboard_page(UnexpectedServices(), section, **arguments)
    assert error.value.code == "INVALID_DASHBOARD_INPUT"


@pytest.mark.parametrize("section,operation", [
    ("models", "model_registry"), ("evaluations", "evaluation_reports"), ("history", "prediction_history"),
])
def test_page_loader_calls_only_matching_service_and_projects_known_fields(section, operation):
    calls = []

    class Services:
        def __getattr__(self, name):
            assert name == operation

            def read(**arguments):
                calls.append(arguments)
                return {"items": [{"prediction_id": "retained", "model_id": "asm_daily_knn", "private": "omit"}],
                        "limit": 10, "offset": 20, "total": 21}

            return read

    page = load_dashboard_page(Services(), section, page_number=3, page_size=10)
    assert calls == [{"limit": 10, "offset": 20}]
    assert page.page_number == page.page_count == 3
    assert "private" not in str(page.table.records()) and "omit" not in str(page.table.records())


@pytest.mark.parametrize("change", [
    {"limit": True}, {"offset": False}, {"total": "1"}, {"offset": 10}, {"items": []},
])
def test_page_loader_rejects_inconsistent_service_envelope(change):
    class Services:
        def prediction_history(self, **arguments):
            return {"items": [{}], "limit": 50, "offset": 0, "total": 1, **change}

    with pytest.raises(ContractError) as error:
        load_dashboard_page(Services(), "history")
    assert error.value.code == "INVALID_DASHBOARD_INPUT"


def test_health_projection_keeps_liveness_separate_and_does_not_expose_unknown_fields():
    table = health_table({"status": "ok", "service": "asm-ml", "schema_version": "1.0.0",
                          "data_readiness": "READY", "private_payload": "not-for-display"})
    assert dict(table.rows) == {"Application liveness": "ok", "Service": "asm-ml", "Schema version": "1.0.0"}
    assert "READY" not in str(table.records()) and "not-for-display" not in str(table.records())
