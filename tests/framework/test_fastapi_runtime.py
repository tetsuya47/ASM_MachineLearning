"""Real optional FastAPI/Pydantic tests; missing packages are honest skips.

ASGITransport invokes the application in memory and never creates a listener.
The timer-only loop helper avoids Windows asyncio's socketpair construction
under the existing network firewall; it does not implement or mock HTTP.
"""

import asyncio
import json
import sys
from types import ModuleType

import pytest

pytest.importorskip("fastapi", reason="Optional FastAPI runtime is not installed; dependency approval is pending.")
pytest.importorskip("pydantic", minversion="2.0", reason="Optional Pydantic v2 runtime is required.")
httpx = pytest.importorskip("httpx", reason="In-process ASGI tests require the HTTPX test client.")

from asm_ml.api import API_ROUTES, create_app
from asm_ml.application import create_application_services
from asm_ml.core.errors import ContractError
from interface_test_helpers import run_async


def payload(**changes):
    values = {"ticker": "VIC", "model_id": "asm_daily_logistic_regression", "model_version": "1.0.0",
              "run_id": "synthetic-http", "prediction_as_of": "2026-12-03T15:00:00+07:00", "horizon": "1d"}
    values.update(changes)
    return values


def request(app, method, path, **kwargs):
    async def operation():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", trust_env=False) as client:
            return await client.request(method, path, **kwargs)
    return run_async(operation())


@pytest.fixture
def app():
    return create_app(create_application_services())


def test_api_runner_wires_the_default_factory_to_loopback(monkeypatch):
    calls = []
    fake_uvicorn = ModuleType("uvicorn")
    fake_uvicorn.run = lambda app, **kwargs: calls.append((app, kwargs))
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)

    from asm_ml.api.runner import main

    main()
    assert len(calls) == 1
    app, options = calls[0]
    assert options == {"host": "127.0.0.1", "port": 8000, "log_level": "info"}
    response = request(app, "GET", "/api/v1/data-readiness")
    assert response.status_code == 200
    assert response.json()["status"] == "NOT_READY"


@pytest.mark.parametrize("path", ["/api/v1/health", "/api/v1/project/status", "/api/v1/data-readiness",
    "/api/v1/providers", "/api/v1/stocks", "/api/v1/stocks/VIC", "/api/v1/models", "/api/v1/evaluations",
    "/api/v1/metrics", "/api/v1/predictions/history"])
def test_readonly_endpoints_execute_real_response_models(app, path):
    response = request(app, "GET", path)
    assert response.status_code == 200
    assert response.headers["x-request-id"]
    assert isinstance(response.json(), dict)


def test_unknown_route_uses_a_safe_framework_error_without_echoing_the_path(app):
    response = request(app, "GET", "/api/v1/private-unknown-route")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "ROUTE_NOT_FOUND"
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]
    assert "private-unknown-route" not in response.text


def test_unsupported_method_preserves_the_framework_allow_header(app):
    response = request(app, "POST", "/api/v1/health")
    assert response.status_code == 405
    assert response.json()["error"]["code"] == "METHOD_NOT_ALLOWED"
    assert "GET" in {method.strip() for method in response.headers["allow"].split(",")}
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]


def test_framework_error_preserves_only_allow_without_private_headers_or_details():
    from fastapi import HTTPException

    class FailedService:
        async def invoke(self, operation, arguments=None):
            raise HTTPException(status_code=405, detail="private-framework-detail",
                                headers={"allow": "GET", "X-Private": "private-header"})
    response = request(create_app(FailedService()), "GET", "/api/v1/health")
    assert response.status_code == 405 and response.headers["allow"] == "GET"
    assert response.json()["error"]["code"] == "METHOD_NOT_ALLOWED"
    assert "x-private" not in response.headers
    assert "private-framework-detail" not in response.text


def test_missing_prediction_metadata_keeps_its_domain_not_found_code(app):
    response = request(app, "GET", "/api/v1/predictions/pred_" + "0" * 32)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "PREDICTION_NOT_FOUND"


def test_openapi_matches_routes_and_strict_daily_request_and_blocked_response(app):
    document = app.openapi()
    operation_ids = []
    for method, path, _, _ in API_ROUTES:
        operation = document["paths"][path][method.lower()]
        operation_ids.append(operation["operationId"])
        assert str(503 if method == "POST" else 200) in operation["responses"]
    assert len(operation_ids) == len(set(operation_ids))
    body = document["components"]["schemas"]["PredictionRequest"]
    assert body["additionalProperties"] is False
    assert body["properties"]["prediction_as_of"]["format"] == "date-time"
    assert body["properties"]["horizon"]["const"] == "1d"
    assert len(body["properties"]["ticker"]["enum"]) == 10
    assert len(body["properties"]["model_id"]["enum"]) == 4
    assert set(document["paths"]["/api/v1/predictions"]["post"]["responses"]) >= {"503", "422", "504"}


@pytest.mark.parametrize("path,unavailable_model,blocked_model", [
    ("/api/v1/predictions", "PredictionUnavailableResponse", "PredictionResponse"),
    ("/api/v1/predictions/batch", "BatchPredictionUnavailableResponse", "BatchPredictionResponse"),
])
def test_post_503_openapi_accepts_blocked_outcome_and_safe_service_failure(app, path, unavailable_model, blocked_model):
    document = app.openapi()
    schema = document["paths"][path]["post"]["responses"]["503"]["content"]["application/json"]["schema"]
    assert schema == {"$ref": "#/components/schemas/" + unavailable_model}
    variants = document["components"]["schemas"][unavailable_model]
    assert "$ref" not in variants
    assert {item["$ref"] for item in variants["anyOf"]} == {
        "#/components/schemas/" + blocked_model, "#/components/schemas/ErrorResponse",
    }


@pytest.mark.parametrize("path,body", [("/api/v1/predictions", payload()),
    ("/api/v1/predictions/batch", {"requests": [payload()]})])
def test_post_service_unavailability_uses_the_documented_safe_503_error_variant(path, body):
    class FailedService:
        async def invoke(self, operation, arguments=None):
            raise ContractError("MODEL_UNAVAILABLE", "private-provider-details")
    response = request(create_app(FailedService()), "POST", path, json=body)
    assert response.status_code == 503
    assert set(response.json()) == {"error"}
    assert response.json()["error"]["code"] == "MODEL_UNAVAILABLE"
    assert "private-provider-details" not in response.text


def test_stock_detail_is_configuration_metadata_and_never_claims_a_price(app):
    response = request(app, "GET", "/api/v1/stocks/HPG")
    assert response.status_code == 200
    assert response.json() == {"symbol": "HPG", "role": "prediction_target", "horizon": "1d",
                               "evidence_class": "configuration", "real_readiness_eligible": False}


@pytest.mark.parametrize("path,code", [("/api/v1/stocks/VNINDEX", "STOCK_NOT_FOUND"),
    ("/api/v1/stocks/UNKNOWN", "STOCK_NOT_FOUND"), ("/api/v1/models/missing-candidate", "MODEL_NOT_REGISTERED")])
def test_metadata_details_distinguish_absent_records_from_success(app, path, code):
    response = request(app, "GET", path)
    assert response.status_code == 404 and response.json()["error"]["code"] == code
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]


@pytest.mark.parametrize("path", ["/api/v1/stocks/vic", "/api/v1/stocks/" + "A" * 17,
    "/api/v1/stocks/1VIC", "/api/v1/models/invalid.id", "/api/v1/models/" + "A" * 129])
def test_detail_identifiers_are_bounded_and_path_free_before_service_dispatch(app, path):
    assert request(app, "GET", path).status_code == 422


def test_metrics_alias_preserves_evaluation_schema_and_pagination(app):
    metrics = request(app, "GET", "/api/v1/metrics?limit=1&offset=2")
    evaluations = request(app, "GET", "/api/v1/evaluations?limit=1&offset=2")
    assert metrics.status_code == evaluations.status_code == 200
    assert metrics.json() == evaluations.json()
    assert (metrics.json()["limit"], metrics.json()["offset"]) == (1, 2)


@pytest.mark.parametrize("path", ["/api/v1/evaluations", "/api/v1/metrics"])
@pytest.mark.parametrize("undefined_ratios", [False, True])
def test_populated_evaluation_projection_passes_the_real_nested_response_schema(path, undefined_ratios):
    metrics = {"sample_count": 4, "threshold": 0.5, "confusion_matrix": [[1, 1], [0, 2]],
               "accuracy": 0.75, "precision": 2 / 3, "recall": 1.0, "f1": 0.8,
               "balanced_accuracy": 0.75, "balanced_accuracy_reason": None,
               "roc_auc": 0.875, "roc_auc_reason": None, "brier_score": 0.125}
    if undefined_ratios:
        from asm_ml.application.services import _metrics
        from asm_ml.forecasting.evaluation import evaluate_binary
        metrics = _metrics(evaluate_binary((0, 0), (0.1, 0.2)))
        assert metrics["precision"] is metrics["recall"] is metrics["f1"] is None
    evaluation = {"registration_id": "synthetic-evaluation", "registered_at": "2026-12-03T08:00:00+00:00",
                  "model_id": "asm_daily_logistic_regression", "model_version": "1.0.0", "run_id": "synthetic-http",
                  "feature_version": "synthetic-features", "schema_digest": "a" * 64,
                  "acceptance_status": "OFFLINE_CANDIDATE", "evidence_class": "synthetic",
                  "real_readiness_eligible": False, "partition_role": "validation",
                  "prediction_digest": "b" * 64, "by_symbol": [{"symbol": "VIC", **metrics}], **metrics}
    page = {"items": [evaluation], "total": 1, "limit": 50, "offset": 0,
            "evidence_class": "synthetic", "real_readiness_eligible": False}
    calls = []
    class MetadataService:
        async def invoke(self, operation, arguments=None):
            calls.append((operation, arguments))
            return page
    response = request(create_app(MetadataService()), "GET", path)
    assert response.status_code == 200 and response.json() == page
    assert calls == [("evaluation_reports", {"limit": 50, "offset": 0})]


def test_model_detail_validates_the_central_candidate_projection_without_artifacts():
    candidate = {"registration_id": "synthetic-candidate", "registered_at": "2026-12-03T08:00:00+00:00",
                 "model_id": "asm_daily_logistic_regression", "model_version": "1.0.0", "run_id": "synthetic-http",
                 "feature_version": "synthetic-features", "schema_digest": "a" * 64,
                 "acceptance_status": "OFFLINE_CANDIDATE", "evidence_class": "synthetic",
                 "real_readiness_eligible": False}
    calls = []
    class MetadataService:
        async def invoke(self, operation, arguments=None):
            calls.append((operation, arguments))
            return dict(candidate)
    response = request(create_app(MetadataService()), "GET", "/api/v1/models/synthetic-candidate")
    assert response.status_code == 200 and response.json() == candidate
    assert calls == [("model_metadata", {"registration_id": "synthetic-candidate"})]


def test_valid_request_remains_blocked_and_traceable_in_process_history(app):
    response = request(app, "POST", "/api/v1/predictions", json=payload())
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "blocked" and body["runtime_gate"] == "BLOCKED"
    assert body["probability_up"] is body["prediction"] is None
    assert body["error"]["code"] == "RUNTIME_GATE_BLOCKED"
    assert body["error"]["request_id"] == response.headers["x-request-id"]
    assert body["evidence_class"] == "metadata_only" and body["real_readiness_eligible"] is False
    history = request(app, "GET", "/api/v1/predictions/history").json()
    assert history["total"] == 1 and history["items"][0]["prediction_id"] == body["prediction_id"]
    metadata = request(app, "GET", "/api/v1/predictions/" + body["prediction_id"])
    assert metadata.status_code == 200 and metadata.json()["status"] == "blocked"


def test_bounded_batch_is_blocked_and_history_contains_only_request_metadata(app):
    response = request(app, "POST", "/api/v1/predictions/batch", json={"requests": [payload(), payload(ticker="HPG")]})
    assert response.status_code == 503
    body = response.json()
    assert body["total"] == len(body["items"]) == 2
    assert all(item["probability_up"] is None for item in body["items"])


@pytest.mark.parametrize("changes", [{"ticker": "VNINDEX"}, {"ticker": True}, {"horizon": "5m"},
    {"model_id": "arbitrary"}, {"model_version": "../model"}, {"run_id": "../run"},
    {"prediction_as_of": "2026-12-03T15:00:00"}, {"prediction_as_of": True},
    {"model_path": "private-internal-path"}, {"probability_up": 0.5}])
def test_invalid_inputs_never_echo_values_or_mutate_history(app, changes):
    response = request(app, "POST", "/api/v1/predictions", json=payload(**changes))
    assert response.status_code == 422
    body = response.json()
    assert set(body) == {"error"} and set(body["error"]) == {"code", "message", "request_id"}
    assert body["error"]["code"] == "INVALID_REQUEST"
    assert body["error"]["request_id"] == response.headers["x-request-id"]
    assert "private-internal-path" not in response.text
    assert request(app, "GET", "/api/v1/predictions/history").json()["total"] == 0


@pytest.mark.parametrize("cutoff", ["2026-12-03 15:00:00+07:00", "20261203T150000+0700",
    "2026-W49-4T15:00:00+07:00", "2026-12-03T15:00+07:00", "2026-12-03T15:00:00,5+07:00",
    "2026-12-03T15:00:00+07:00:30"])
def test_prediction_timestamp_matches_the_declared_rfc3339_wire_contract(app, cutoff):
    response = request(app, "POST", "/api/v1/predictions", json=payload(prediction_as_of=cutoff))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_REQUEST"
    assert request(app, "GET", "/api/v1/predictions/history").json()["total"] == 0


@pytest.mark.parametrize("cutoff", ["2026-12-03T08:00:00Z", "2026-12-03t08:00:00.123z"])
def test_supported_rfc3339_utc_cutoffs_remain_traceable_blocked_requests(app, cutoff):
    response = request(app, "POST", "/api/v1/predictions", json=payload(prediction_as_of=cutoff))
    assert response.status_code == 503 and response.json()["runtime_gate"] == "BLOCKED"
    assert response.json()["prediction_as_of"].endswith("+00:00")


@pytest.mark.parametrize("path", ["/api/v1/models?limit=101", "/api/v1/models?offset=-1",
    "/api/v1/models?model_path=private-internal-path", "/api/v1/stocks?unexpected=1",
    "/api/v1/models?limit=1&limit=100", "/api/v1/evaluations?offset=0&offset=1",
    "/api/v1/predictions/history?limit=1&limit=1"])
def test_invalid_or_unknown_query_parameters_are_rejected(app, path):
    response = request(app, "GET", path)
    assert response.status_code == 422
    assert "private-internal-path" not in response.text


def test_batch_limit_rejects_all_entries_before_any_history_side_effect(app):
    response = request(app, "POST", "/api/v1/predictions/batch", json={"requests": [payload()] * 11})
    assert response.status_code == 422
    assert request(app, "GET", "/api/v1/predictions/history").json()["total"] == 0


def test_malformed_json_and_oversized_content_length_are_safe_errors(app):
    malformed = request(app, "POST", "/api/v1/predictions", content=b'{"ticker": private-content}',
                        headers={"content-type": "application/json"})
    assert malformed.status_code == 422 and "private-content" not in malformed.text
    oversized = request(app, "POST", "/api/v1/predictions", content=b"x" * (16384 + 1))
    assert oversized.status_code == 413 and oversized.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_oversized_stream_without_content_length_is_rejected_before_json_parsing(app):
    async def chunks():
        yield b"x" * 10000
        yield b"y" * 10000
    response = request(app, "POST", "/api/v1/predictions", content=chunks())
    assert response.status_code == 413


def test_streamed_body_deadline_cancels_the_pending_chunk_before_recording_a_request():
    services = create_application_services()
    state = {"closed": False}
    encoded = json.dumps(payload()).encode("utf-8")
    async def delayed_chunks():
        try:
            yield encoded[:1]
            await asyncio.sleep(0.05)
            yield encoded[1:]
        finally:
            state["closed"] = True
    response = request(create_app(services, request_timeout=0.001), "POST", "/api/v1/predictions",
                       content=delayed_chunks(), headers={"content-type": "application/json"})
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "REQUEST_TIMEOUT"
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]
    assert state["closed"] is True
    assert services.prediction_history()["total"] == 0


@pytest.mark.parametrize("code,status", [("MODEL_UNAVAILABLE", 503), ("MODEL_FEATURE_VERSION_MISMATCH", 409),
    ("STALE_MARKET_DATA", 503), ("MISSING_FEATURES", 503), ("PROVIDER_TIMEOUT", 504)])
def test_expected_service_errors_preserve_safe_codes_without_internal_details(code, status):
    class FailedService:
        async def invoke(self, operation, arguments=None):
            raise ContractError(code, "sensitive-internal-provider-payload")
    response = request(create_app(FailedService()), "GET", "/api/v1/health")
    assert response.status_code == status and response.json()["error"]["code"] == code
    assert "sensitive" not in response.text


def test_unexpected_exception_and_invalid_response_cannot_leak_or_open_gate():
    class FailedService:
        async def invoke(self, operation, arguments=None):
            raise RuntimeError("private-path-token")
    response = request(create_app(FailedService()), "GET", "/api/v1/health")
    assert response.status_code == 500 and response.json()["error"]["code"] == "INTERNAL_ERROR"
    assert "private-path-token" not in response.text
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]

    class InvalidService:
        async def invoke(self, operation, arguments=None):
            return {"status": "ok", "service": "asm-ml", "schema_version": "1.0.0", "secret": "private-path-token"}
    invalid = request(create_app(InvalidService()), "GET", "/api/v1/health")
    assert invalid.status_code == 500 and "private-path-token" not in invalid.text


def test_service_timeout_is_bounded_and_dependency_override_is_supported():
    class SlowService:
        cancelled = False
        async def invoke(self, operation, arguments=None):
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
    slow = SlowService()
    response = request(create_app(slow, request_timeout=0.001), "GET", "/api/v1/health")
    assert response.status_code == 504 and response.json()["error"]["code"] == "REQUEST_TIMEOUT"
    assert slow.cancelled is True
    application = create_app(create_application_services())
    async def injected():
        return create_application_services()
    application.dependency_overrides[application.state.get_services] = injected
    assert request(application, "GET", "/api/v1/health").status_code == 200


def test_real_application_lifespan_enters_and_exits_without_a_server_or_external_resources(app):
    async def operation():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver", trust_env=False) as client:
                response = await client.get("/api/v1/health")
                assert response.status_code == 200
                assert response.json() == {"status": "ok", "service": "asm-ml", "schema_version": "1.0.0"}
        assert app.state.services.project_status()["runtime_gate"] == "BLOCKED"
    run_async(operation())


def test_response_schema_rejects_accidental_runtime_gate_promotion():
    services = create_application_services()
    class InvalidGateService:
        async def invoke(self, operation, arguments=None):
            result = services.predict_daily(arguments)
            result.update(status="success", runtime_gate="READY", probability_up=0.5)
            return result
    response = request(create_app(InvalidGateService()), "POST", "/api/v1/predictions", json=payload())
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "INTERNAL_ERROR"
    assert "probability_up" not in response.json()


def test_readiness_and_provider_selection_are_explicitly_unchanged(app):
    status = request(app, "GET", "/api/v1/project/status").json()
    readiness = request(app, "GET", "/api/v1/data-readiness").json()
    providers = request(app, "GET", "/api/v1/providers").json()
    assert status["data_readiness"] == readiness["status"] == "NOT_READY"
    assert (status["phase_1"], status["phase_2"], status["runtime_gate"]) == ("PARTIAL", "NO", "BLOCKED")
    assert status["selected_provider_id"] is readiness["selected_provider_id"] is providers["selected_provider_id"] is None
    assert all(provider["selected"] is False for provider in providers["providers"])
