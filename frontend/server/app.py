"""One FastAPI application with same-origin Dash mounted at the root."""
from contextlib import asynccontextmanager
import sys
from urllib.parse import urlsplit
from uuid import uuid4
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.wsgi import WSGIMiddleware
from starlette.responses import JSONResponse
from .api import router
from .capital_api import capital_router
from .market_api import market_router
from .service import AccountError, AccountService
from .settings import AuthSettings


def create_app(settings=None, *, dashboard=True, accounts=None):
    settings = settings or AuthSettings.from_env()
    accounts = accounts or AccountService(settings)

    @asynccontextmanager
    async def lifespan(_app):
        accounts.initialize()
        yield

    app = FastAPI(title="StockInsight Accounts", version="1.0.0", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.accounts = accounts

    def error(status, code, message, request_id=None):
        return JSONResponse({"error": {"code": code, "message": message, "request_id": request_id}}, status_code=status)

    @app.exception_handler(AccountError)
    async def account_error(request, exc):
        return error(exc.status, exc.code, exc.message, request.state.request_id)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Never serialize Pydantic's input field (it can contain passwords).
        return error(422, "invalid_request", "Thông tin gửi lên không hợp lệ. Kiểm tra các trường và thử lại.", request.state.request_id)

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return error(exc.status_code, "request_failed", "Yêu cầu không được hỗ trợ.", request.state.request_id)

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        request.state.request_id = uuid4().hex
        if request.headers.get("host") != urlsplit(settings.origin).netloc:
            return error(400, "invalid_host", "Địa chỉ truy cập không hợp lệ.", request.state.request_id)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            if request.headers.get("origin") != settings.origin:
                return error(403, "invalid_origin", "Nguồn yêu cầu không hợp lệ.", request.state.request_id)
            is_api = request.url.path.startswith("/api/")
            if is_api and request.headers.get("x-asm-request") != "1":
                return error(403, "invalid_request_header", "Yêu cầu không hợp lệ.", request.state.request_id)
            maximum = 65536 if is_api else 2097152
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > maximum:
                    return error(413, "request_too_large", "Nội dung gửi lên quá lớn.", request.state.request_id)
            request._body = bytes(body)
        try:
            response = await call_next(request)
        except Exception:
            response = error(500, "internal_error", "Không thể xử lý yêu cầu lúc này. Vui lòng thử lại sau.", request.state.request_id)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Request-ID"] = request.state.request_id
        req_path = request.url.path
        if req_path.startswith("/_dash-component-suites/"):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif req_path.startswith("/assets/"):
            response.headers["Cache-Control"] = "public, max-age=86400"
        else:
            response.headers["Cache-Control"] = "no-store"
        return response

    app.add_middleware(GZipMiddleware, minimum_size=1024)

    app.include_router(router)
    app.include_router(market_router)
    app.include_router(capital_router)

    # Unknown API routes must never fall through to the dashboard's HTML route.
    @app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"], include_in_schema=False)
    def missing_api(path: str):
        return error(404, "endpoint_not_available", "Endpoint này chưa được triển khai.")

    if dashboard is not False:
        if dashboard is True:
            from pathlib import Path
            project = Path(__file__).absolute().parents[2]
            if str(project) not in sys.path:
                sys.path.insert(0, str(project))
            from frontend.app import app as dash_app
        else:
            dash_app = dashboard
        dash_app.server.extensions["asm_accounts"] = accounts
        app.mount("/", WSGIMiddleware(dash_app.server))
    return app
