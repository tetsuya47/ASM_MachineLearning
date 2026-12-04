"""Optional API boundaries that can be checked without a framework install."""

import builtins
import asyncio
import importlib
import sys

import pytest

from asm_ml.api import API_ROUTES, create_app
from asm_ml.api.app import MAX_BODY_BYTES, _limits, _RequestBoundary, _validate_query
from asm_ml.core.errors import ContractError
from interface_test_helpers import run_async


def test_optional_api_package_import_does_not_load_frameworks_or_configuration():
    before = set(sys.modules)
    import asm_ml.api as api
    importlib.reload(api)
    assert not any(name.split(".")[0] in {"fastapi", "pydantic", "starlette", "uvicorn"}
                   for name in set(sys.modules) - before)
    assert callable(api.create_app)


def test_missing_fastapi_is_an_explicit_dependency_error_before_service_creation(monkeypatch):
    real_import = builtins.__import__
    def blocked_import(name, *args, **kwargs):
        if name == "fastapi" or name.startswith("fastapi."):
            raise ImportError("simulated-missing-optional-package")
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(ContractError) as error:
        create_app()
    assert error.value.code == "DEPENDENCY_UNAVAILABLE"
    assert "simulated" not in str(error.value)


@pytest.mark.parametrize("timeout,size", ((True, 16384), (0, 16384), (31, 16384),
    (float("nan"), 16384), (float("inf"), 16384), ("2", 16384), (2, True), (2, 0),
    (2, 65537), (2, 16384.0), pytest.param(10 ** 10000, 16384, id="huge-timeout")))
def test_factory_limits_fail_before_optional_runtime_resolution(timeout, size):
    with pytest.raises(ContractError) as error:
        create_app(request_timeout=timeout, max_body_bytes=size)
    assert error.value.code == "INVALID_REQUEST"


def test_explicit_representation_limits_have_inclusive_bounded_edges():
    _limits(0.001, 1024)
    _limits(30, 65536)
    assert MAX_BODY_BYTES == 16 * 1024


def test_public_routes_are_unique_versioned_and_use_explicit_response_schema_names():
    keys = tuple((method, path) for method, path, _, _ in API_ROUTES)
    assert len(keys) == len(set(keys)) == 14
    assert all(path.startswith("/api/v1/") and name.endswith("Response") for _, path, _, name in API_ROUTES)
    assert {operation for method, _, operation, _ in API_ROUTES if method == "POST"} == {"predict_daily", "predict_batch"}


@pytest.mark.parametrize("operation", ("model_registry", "evaluation_reports", "prediction_history"))
def test_paginated_query_has_one_unambiguous_value_per_supported_field(operation):
    _validate_query(operation, (("limit", "10"), ("offset", "0")))
    for fields in ((("limit", "1"), ("limit", "100")), (("offset", "0"), ("offset", "1")),
                   (("limit", "1"), ("path", "private-content"))):
        with pytest.raises(ContractError) as error:
            _validate_query(operation, fields)
        assert error.value.code == "INVALID_REQUEST"
        assert "private-content" not in str(error.value)


@pytest.mark.parametrize("operation", ("health", "universe", "predict_daily", "predict_batch", "prediction_metadata",
                                       "stock_metadata", "model_metadata"))
def test_nonpaginated_operations_do_not_accept_query_fields(operation):
    _validate_query(operation, ())
    with pytest.raises(ContractError) as error:
        _validate_query(operation, (("limit", "10"),))
    assert error.value.code == "INVALID_REQUEST"


def _boundary_case(messages, *, headers=(), delay=0, timeout=0.1):
    observed, errors, responses = [], [], []
    scope = {"type": "http", "headers": list(headers)}
    async def receive():
        if delay:
            await asyncio.sleep(delay)
        return messages.pop(0)
    async def send(message):
        responses.append(message)
    async def downstream(scope, receive, send):
        observed.append(await receive())
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})
    def error_response(code, request_id):
        async def respond(scope, receive, send):
            errors.append((code, request_id))
            await send({"type": "http.response.start", "status": 413 if code == "PAYLOAD_TOO_LARGE" else 504,
                        "headers": []})
            await send({"type": "http.response.body", "body": b"bounded"})
        return respond
    boundary = _RequestBoundary(downstream, max_body_bytes=16384, request_timeout=timeout, error_response=error_response)
    run_async(boundary(scope, receive, send))
    return observed, errors, responses


def test_raw_content_length_limit_precedes_body_consumption_or_service_dispatch():
    messages = [{"type": "http.request", "body": b"never-consumed"}]
    observed, errors, responses = _boundary_case(messages, headers=((b"content-length", b"16385"),))
    assert messages and not observed and errors[0][0] == "PAYLOAD_TOO_LARGE"
    assert (b"x-request-id", errors[0][1].encode("ascii")) in responses[0]["headers"]


def test_untrusted_enormous_content_length_text_is_bounded_before_integer_conversion():
    observed, errors, _ = _boundary_case([], headers=((b"content-length", b"9" * 5000),))
    assert not observed and errors[0][0] == "PAYLOAD_TOO_LARGE"


def test_chunked_body_limit_precedes_downstream_json_or_service_execution():
    observed, errors, _ = _boundary_case([
        {"type": "http.request", "body": b"x" * 10000, "more_body": True},
        {"type": "http.request", "body": b"y" * 7000, "more_body": False},
    ])
    assert not observed and errors[0][0] == "PAYLOAD_TOO_LARGE"


def test_valid_chunked_body_replays_the_exact_bytes_and_adds_correlation():
    observed, errors, responses = _boundary_case([
        {"type": "http.request", "body": b'{"key":', "more_body": True},
        {"type": "http.request", "body": b'"value"}', "more_body": False},
    ])
    assert not errors
    assert observed == [{"type": "http.request", "body": b'{"key":"value"}', "more_body": False}]
    assert any(name == b"x-request-id" for name, _ in responses[0]["headers"])


def test_body_deadline_is_shared_across_chunks_instead_of_resetting_per_chunk():
    observed, errors, _ = _boundary_case([
        {"type": "http.request", "body": b"", "more_body": True},
        {"type": "http.request", "body": b"", "more_body": True},
        {"type": "http.request", "body": b"", "more_body": False},
    ], delay=0.015, timeout=0.035)
    assert not observed and errors[0][0] == "REQUEST_TIMEOUT"
