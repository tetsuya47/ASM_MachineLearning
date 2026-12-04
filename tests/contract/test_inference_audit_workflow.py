"""Actual application/ASGI/MCP blocked governance and atomic in-memory audit."""

from datetime import datetime, timezone
from pathlib import Path
import json
from threading import Thread

import pytest

from asm_ml.application import ApplicationServices
from asm_ml.config import load_config
from asm_ml.core.errors import ContractError
from asm_ml.mcp import MCPToolDispatcher
from interface_test_helpers import run_async
from unit.test_application_services import payload


_CLOCK = datetime(2026, 12, 3, 10, tzinfo=timezone.utc)


def services(**kwargs):
    return ApplicationServices(load_config(Path(__file__).parents[2] / "configs"), clock=lambda: _CLOCK, **kwargs)


def test_blocked_request_has_observed_audit_time_and_never_prediction_time():
    app = services()
    result = app.predict_daily(payload(dataset_ref="requested-dataset", lineage_ref="requested-lineage"))
    assert result["request_recorded_at"] == _CLOCK.isoformat()
    assert result["prediction_generated_at"] is result["input_snapshot_id"] is result["executed_lineage_ref"] is None
    assert result["lineage_verification"] == "UNVERIFIED"
    governance = result["inference_governance"]
    assert governance["runtime_gate"] == "BLOCKED" and governance["production_eligible"] is False
    assert governance["metadata_check_passed"] is False
    assert {"RUNTIME_GATE_BLOCKED", "MODEL_METADATA_MISSING", "MODEL_ACCEPTANCE_MISSING"} <= set(governance["reason_codes"])
    event, = app.prediction_audit()["items"]
    assert event["audit_id"] == result["audit_id"] and event["request_digest"] == result["request_digest"]
    assert event["prediction_ids"] == [result["prediction_id"]]
    assert event["sequence_number"] == 1 and event["recorded_at"] == _CLOCK.isoformat()
    assert event["outcome"] == "BLOCKED" and event["error_code"] == "RUNTIME_GATE_BLOCKED"
    event["prediction_ids"].clear()
    assert app.prediction_audit()["items"][0]["prediction_ids"]


def test_equivalent_cutoff_offsets_bind_the_same_command_but_new_request_ids():
    app = services()
    first = app.predict_daily(payload(prediction_as_of="2026-12-03T09:00:00Z"))
    second = app.predict_daily(payload(prediction_as_of="2026-12-03T16:00:00+07:00"))
    assert first["request_digest"] == second["request_digest"]
    assert first["prediction_id"] != second["prediction_id"]
    assert first["audit_id"] != second["audit_id"]


def test_invalid_batch_records_one_safe_rejection_and_no_partial_history():
    app = services()
    private = "untrusted-private-payload"
    with pytest.raises(ContractError):
        app.predict_batch({"requests": [payload(), payload(run_id="../" + private)]})
    assert app.prediction_history()["total"] == 0
    event, = app.prediction_audit()["items"]
    assert event["operation"] == "predict_batch" and event["outcome"] == "REJECTED"
    assert event["request_digest"] is None and event["prediction_ids"] == []
    assert private not in json.dumps(app.prediction_audit())


def test_full_batch_shares_one_audit_commit_and_independent_history_retention():
    app = services(history_capacity=1, audit_capacity=2)
    result = app.predict_batch({"requests": [payload(ticker="VIC"), payload(ticker="HPG")]})
    first, second = result["items"]
    assert first["audit_id"] == second["audit_id"] and first["request_digest"] == second["request_digest"]
    assert app.prediction_history()["total"] == 1
    assert app.prediction_audit()["items"][0]["prediction_ids"] == [first["prediction_id"], second["prediction_id"]]
    app.predict_daily(payload())
    app.predict_daily(payload())
    assert [event["sequence_number"] for event in app.prediction_audit()["items"]] == [3, 2]


@pytest.mark.parametrize("kind", ["naive", "exception"])
def test_audit_clock_failure_leaves_no_partial_metadata(kind):
    app = services()
    def invalid_clock():
        if kind == "exception":
            raise RuntimeError("private clock failure")
        return datetime(2026, 12, 3)
    app._clock = invalid_clock
    with pytest.raises(ContractError) as error:
        app.predict_batch({"requests": [payload(), payload(ticker="HPG")]})
    assert error.value.code == "AUDIT_UNAVAILABLE"
    assert app.prediction_history()["total"] == app.prediction_audit()["total"] == 0
    assert "private" not in str(error.value)


def test_concurrent_threads_share_atomic_history_and_unique_audit_sequence():
    app = services()
    errors = []
    def operation(index):
        try:
            app.predict_daily(payload(run_id="synthetic-thread-" + str(index)))
        except Exception as error:
            errors.append(error)
    threads = [Thread(target=operation, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert not errors
    assert app.prediction_history()["total"] == app.prediction_audit()["total"] == 8
    events = app.prediction_audit()["items"]
    assert [item["sequence_number"] for item in events] == list(range(8, 0, -1))
    assert {item["audit_id"] for item in events} == {item["audit_id"] for item in app.prediction_history()["items"]}


def test_asgi_mcp_and_history_preserve_the_same_governance_audit_reference():
    httpx = pytest.importorskip("httpx")
    from asm_ml.api import create_app
    app = services()
    dispatcher = MCPToolDispatcher(app)

    async def exchange():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(app)),
                                     base_url="http://synthetic.test", trust_env=False) as client:
            response = await client.post("/api/v1/predictions", json=payload())
            assert response.status_code == 503
            result = response.json()
            mcp = await dispatcher.call("prediction_metadata", {"prediction_id": result["prediction_id"]})
            assert mcp["status"] == "success"
            for name in ("audit_id", "request_digest", "request_recorded_at", "inference_governance"):
                assert result[name] == mcp["data"][name]
            document = (await client.get("/api/v1/openapi.json")).json()
            schema = document["components"]["schemas"]["PredictionResponse"]["properties"]
            assert {"audit_id", "inference_governance", "prediction_generated_at"} <= set(schema)
            return result

    result = run_async(exchange())
    assert app.prediction_audit()["items"][0]["audit_id"] == result["audit_id"]
    assert result["prediction_generated_at"] is None


@pytest.mark.parametrize("options", [{"audit_capacity": 0}, {"audit_capacity": True}, {"audit_capacity": 10001}, {"clock": "clock"}])
def test_audit_configuration_is_bounded(options):
    config = load_config(Path(__file__).parents[2] / "configs")
    with pytest.raises(ContractError):
        ApplicationServices(config, **options)
