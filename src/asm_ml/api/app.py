"""Thin, optional FastAPI composition over the central offline application layer.

Importing this module performs no framework import, configuration read, server
startup or data access. Only ``create_app`` resolves optional dependencies and
constructs services. Routes expose metadata and blocked Daily requests only.
"""

import asyncio
from math import isfinite
from uuid import uuid4

from asm_ml.core.errors import ContractError


API_ROUTES = (
    ("GET", "/api/v1/health", "health", "HealthResponse"),
    ("GET", "/api/v1/project/status", "project_status", "ProjectStatusResponse"),
    ("GET", "/api/v1/data-readiness", "data_readiness", "DataReadinessResponse"),
    ("GET", "/api/v1/providers", "provider_status", "ProvidersResponse"),
    ("GET", "/api/v1/stocks", "universe", "UniverseResponse"),
    ("GET", "/api/v1/stocks/{ticker}", "stock_metadata", "StockResponse"),
    ("GET", "/api/v1/models", "model_registry", "ModelsResponse"),
    ("GET", "/api/v1/models/{registration_id}", "model_metadata", "ModelResponse"),
    ("GET", "/api/v1/evaluations", "evaluation_reports", "EvaluationsResponse"),
    ("GET", "/api/v1/metrics", "evaluation_reports", "EvaluationsResponse"),
    ("GET", "/api/v1/predictions/history", "prediction_history", "PredictionHistoryResponse"),
    ("GET", "/api/v1/predictions/{prediction_id}", "prediction_metadata", "PredictionResponse"),
    ("POST", "/api/v1/predictions", "predict_daily", "PredictionResponse"),
    ("POST", "/api/v1/predictions/batch", "predict_batch", "BatchPredictionResponse"),
)
MAX_BODY_BYTES = 16 * 1024
_PAGES = frozenset({"model_registry", "evaluation_reports", "prediction_history"})


def _runtime():
    try:
        from fastapi import FastAPI, Request, Response, Depends, Query, Path
        from fastapi.exceptions import RequestValidationError
        from fastapi.responses import JSONResponse
        from starlette.exceptions import HTTPException
        import pydantic
        if not pydantic.__version__.startswith("2."):
            raise ImportError
    except ImportError:
        raise ContractError("DEPENDENCY_UNAVAILABLE", "The optional FastAPI and Pydantic v2 runtime is unavailable.") from None
    return FastAPI, Request, Response, Depends, Query, Path, RequestValidationError, JSONResponse, HTTPException


def _limits(request_timeout, max_body_bytes):
    try:
        valid_time = type(request_timeout) in (int, float) and isfinite(request_timeout) and 0.001 <= request_timeout <= 30
    except (TypeError, ValueError, OverflowError):
        valid_time = False
    if not valid_time or type(max_body_bytes) is not int or not 1024 <= max_body_bytes <= 65536:
        raise ContractError("INVALID_REQUEST", "API deadlines and request-size limits must be explicitly bounded.")


def _validate_query(operation, query_items):
    """Reject ambiguous repeated query fields before application dispatch."""
    allowed = {"limit", "offset"} if operation in _PAGES else set()
    seen = set()
    for name, _ in query_items:
        if name not in allowed or name in seen:
            raise ContractError("INVALID_REQUEST", "Unexpected or repeated query fields.")
        seen.add(name)


class _RequestBoundary:
    """Bound raw ASGI bodies before JSON parsing; never echo request content."""

    def __init__(self, app, *, max_body_bytes, request_timeout, error_response):
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.request_timeout = request_timeout
        self.error_response = error_response

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id

        async def correlated_send(message):
            if message["type"] == "http.response.start":
                message = {**message, "headers": [(name, value) for name, value in message.get("headers", ())
                                                    if name.lower() != b"x-request-id"] + [(b"x-request-id", request_id.encode("ascii"))]}
            await send(message)

        lengths = [value for name, value in scope.get("headers", ()) if name.lower() == b"content-length"]
        if lengths:
            try:
                if len(lengths) != 1 or not lengths[0].isdigit():
                    raise ValueError
                # Bound representation before converting untrusted integer text.
                if len(lengths[0]) > 10 or int(lengths[0]) > self.max_body_bytes:
                    return await self.error_response("PAYLOAD_TOO_LARGE", request_id)(scope, receive, correlated_send)
            except (ValueError, TypeError, OverflowError):
                return await self.error_response("INVALID_REQUEST", request_id)(scope, receive, correlated_send)
        body = bytearray()
        deadline = asyncio.get_running_loop().time() + self.request_timeout
        while True:
            try:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise TimeoutError
                message = await asyncio.wait_for(receive(), remaining)
            except TimeoutError:
                return await self.error_response("REQUEST_TIMEOUT", request_id)(scope, receive, correlated_send)
            if message["type"] != "http.request":
                return await self.error_response("INVALID_REQUEST", request_id)(scope, receive, correlated_send)
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_body_bytes:
                return await self.error_response("PAYLOAD_TOO_LARGE", request_id)(scope, receive, correlated_send)
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        replayed = False

        async def bounded_receive():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        return await self.app(scope, bounded_receive, correlated_send)


def create_app(services=None, *, request_timeout: float = 2.0, max_body_bytes: int = MAX_BODY_BYTES):
    """Build a real optional app, without listening or opening the runtime gate.

    Dependency injection can supply ApplicationServices or an object exposing
    the same async ``invoke`` contract for isolated tests. No external service
    is created or called by this factory.
    """
    _limits(request_timeout, max_body_bytes)
    (FastAPI, Request, Response, Depends, Query, Path, validation_error, JSONResponse, HTTPException) = _runtime()
    from asm_ml.application import create_application_services, public_error, http_status
    from .schemas import build_schemas

    schemas = build_schemas()
    services = create_application_services() if services is None else services
    if not callable(getattr(services, "invoke", None)):
        raise ContractError("INVALID_REQUEST", "An explicit central application service is required.")
    app = FastAPI(title="ASM offline interfaces", version="1.0.0", docs_url=None, redoc_url=None,
                  openapi_url="/api/v1/openapi.json")
    app.state.services = services

    def error_response(code, request_id):
        failure = ContractError(code, "")
        payload = public_error(failure)
        payload["error"]["request_id"] = request_id
        validated = schemas["ErrorResponse"].model_validate(payload).model_dump(mode="json")
        return JSONResponse(validated, status_code=http_status(failure), headers={"X-Request-ID": request_id})

    async def service_dependency(request: Request):
        return request.app.state.services

    app.state.get_services = service_dependency

    async def call_service(request, service, operation, arguments=None):
        _validate_query(operation, request.query_params.multi_items())
        try:
            result = await asyncio.wait_for(service.invoke(operation, arguments), timeout=request_timeout)
        except TimeoutError:
            raise ContractError("REQUEST_TIMEOUT", "Application deadline exceeded.") from None
        # Correlation belongs to the transport response. ApplicationServices
        # returns detached metadata, so process-local history is not altered.
        if isinstance(result, dict):
            for item in (result, *result.get("items", ())):
                if isinstance(item, dict) and isinstance(item.get("error"), dict):
                    item["error"]["request_id"] = request.state.request_id
        return result

    async def validation_handler(request: Request, exc):
        return error_response("INVALID_REQUEST", request.state.request_id)

    async def exception_handler(request: Request, exc):
        payload = public_error(exc)
        payload["error"]["request_id"] = request.state.request_id
        validated = schemas["ErrorResponse"].model_validate(payload).model_dump(mode="json")
        return JSONResponse(validated, status_code=http_status(exc), headers={"X-Request-ID": request.state.request_id})

    async def http_exception_handler(request: Request, exc):
        # Framework errors have a safe fixed vocabulary; never return its raw detail.
        code = {404: "ROUTE_NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "INVALID_REQUEST")
        response = error_response(code, request.state.request_id)
        response.status_code = exc.status_code
        if exc.status_code == 405:
            for name, value in (exc.headers or {}).items():
                if name.lower() == "allow":
                    response.headers["Allow"] = value
                    break
        return response

    app.add_exception_handler(validation_error, validation_handler)
    app.add_exception_handler(ContractError, exception_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(Exception, exception_handler)
    app.add_middleware(_RequestBoundary, max_body_bytes=max_body_bytes, request_timeout=request_timeout,
                       error_response=error_response)
    error_docs = {status: {"model": schemas["ErrorResponse"]} for status in (404, 405, 409, 413, 422, 500, 503, 504)}

    def plain_endpoint(operation):
        async def endpoint(request: Request, service=Depends(service_dependency)):
            return await call_service(request, service, operation)
        return endpoint

    def page_endpoint(operation):
        async def endpoint(request: Request, limit: int = Query(50, ge=1, le=100),
                           offset: int = Query(0, ge=0, le=1_000_000), service=Depends(service_dependency)):
            return await call_service(request, service, operation, {"limit": limit, "offset": offset})
        return endpoint

    async def prediction_metadata(request: Request,
                                  prediction_id: str = Path(pattern=r"^pred_[0-9a-f]{32}$"),
                                  service=Depends(service_dependency)):
        return await call_service(request, service, "prediction_metadata", {"prediction_id": prediction_id})

    async def stock_metadata(request: Request,
                             ticker: str = Path(pattern=r"^[A-Z][A-Z0-9]{0,15}$"),
                             service=Depends(service_dependency)):
        return await call_service(request, service, "stock_metadata", {"ticker": ticker})

    async def model_metadata(request: Request,
                             registration_id: str = Path(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$"),
                             service=Depends(service_dependency)):
        return await call_service(request, service, "model_metadata", {"registration_id": registration_id})

    async def predict_daily(payload: schemas["PredictionRequest"], request: Request,
                            service=Depends(service_dependency)):
        return await call_service(request, service, "predict_daily", payload.model_dump())

    async def predict_batch(payload: schemas["BatchPredictionRequest"], request: Request,
                            service=Depends(service_dependency)):
        return await call_service(request, service, "predict_batch", payload.model_dump())

    for method, path, operation, model_name in API_ROUTES:
        endpoint = (predict_daily if operation == "predict_daily" else predict_batch if operation == "predict_batch"
                    else prediction_metadata if operation == "prediction_metadata"
                    else stock_metadata if operation == "stock_metadata"
                    else model_metadata if operation == "model_metadata"
                    else page_endpoint(operation) if operation in _PAGES else plain_endpoint(operation))
        route_errors = dict(error_docs)
        status = 503 if method == "POST" else 200
        if method == "POST":
            # Valid requests are traceable blocked outcomes, with their own full
            # response schema. An unavailable application service can also fail
            # with the generic exception envelope at the same HTTP status.
            unavailable_model = ("PredictionUnavailableResponse" if operation == "predict_daily"
                                 else "BatchPredictionUnavailableResponse")
            route_errors[503] = {"model": schemas[unavailable_model]}
        app.add_api_route(path, endpoint, methods=[method], response_model=schemas[model_name],
                          response_model_exclude_unset=True,
                          status_code=status, operation_id="metrics" if path == "/api/v1/metrics" else operation,
                          responses=route_errors)
    return app


__all__ = ["API_ROUTES", "MAX_BODY_BYTES", "create_app"]
