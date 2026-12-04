"""Thin HTTP adapter over the account service; same-origin session cookies."""
from fastapi import APIRouter, Depends, Query, Request, Response
from .service import AccountError, valid_email
from .schemas import (AuditResponse, EmailInput, HistoryResponse, LoginInput, Message, PasswordInput,
    ProfileInput, RegisterInput, StatusInput, SummaryResponse, UserResponse, UsersResponse, WatchlistInput, WatchlistResponse,
    AdminPasswordInput, CustomerAdmin, CustomersResponse, CustomerUpdate, MyCustomerResponse)

router = APIRouter(prefix="/api/v1")


def service(request: Request):
    return request.app.state.accounts


def token(request):
    return request.cookies.get(request.app.state.accounts.settings.session_cookie)


def client(request):
    # Do not trust X-Forwarded-For supplied by a client.
    return request.client.host if request.client else "unknown"


def authenticated_write(request: Request, accounts=Depends(service)):
    accounts.verify_csrf(token(request), request.cookies.get(accounts.settings.csrf_cookie), request.headers.get("x-csrf-token"))
    return accounts


def set_session(response, settings, session, csrf):
    props = dict(max_age=settings.session_seconds, secure=settings.secure_cookie, samesite="strict", path="/")
    response.set_cookie(settings.session_cookie, session, httponly=True, **props)
    response.set_cookie(settings.csrf_cookie, csrf, httponly=False, **props)


def clear_session(response, settings):
    for key in (settings.session_cookie, settings.csrf_cookie):
        response.delete_cookie(key, path="/", secure=settings.secure_cookie, samesite="strict")


@router.post("/auth/login", response_model=UserResponse)
def login(data: LoginInput, request: Request, response: Response, accounts=Depends(service)):
    user, session, csrf = accounts.login(data.identifier, data.password, client(request), token(request))
    set_session(response, accounts.settings, session, csrf)
    return {"user": user}


@router.get("/auth/me", response_model=UserResponse)
def me(request: Request, accounts=Depends(service)):
    return {"user": accounts.current_user(token(request))}


@router.post("/auth/logout", response_model=Message)
def logout(request: Request, response: Response, accounts=Depends(authenticated_write)):
    accounts.logout(token(request))
    clear_session(response, accounts.settings)
    return {"message": "Đã đăng xuất."}


@router.post("/auth/register", response_model=UserResponse, status_code=201)
def register(data: RegisterInput, request: Request, accounts=Depends(service)):
    return {"user": accounts.register(data.email, data.password, data.display_name, client(request))}


@router.post("/auth/forgot-password", response_model=Message)
def forgot(data: EmailInput, request: Request, accounts=Depends(service)):
    accounts.limit("forgot-password", client(request), 5, 300)
    valid_email(data.email.strip())
    raise AccountError(503, "email_unavailable", "Chưa cấu hình dịch vụ gửi email. Vui lòng liên hệ quản trị viên; chưa có email được gửi.")


@router.patch("/users/me", response_model=UserResponse)
def profile(data: ProfileInput, request: Request, accounts=Depends(authenticated_write)):
    return {"user": accounts.update_profile(token(request), data.display_name)}


@router.post("/users/me/password", response_model=Message)
def password(data: PasswordInput, request: Request, response: Response, accounts=Depends(authenticated_write)):
    accounts.change_password(token(request), data.current_password, data.new_password, client(request))
    clear_session(response, accounts.settings)
    return {"message": "Đã đổi mật khẩu và kết thúc các phiên. Vui lòng đăng nhập lại."}


@router.get("/users/me/watchlist", response_model=WatchlistResponse)
def read_watchlist(request: Request, accounts=Depends(service)):
    return {"tickers": accounts.watchlist(token(request))}


@router.put("/users/me/watchlist", response_model=WatchlistResponse)
def write_watchlist(data: WatchlistInput, request: Request, accounts=Depends(authenticated_write)):
    return {"tickers": accounts.watchlist(token(request), data.tickers)}


@router.get("/users/me/predictions", response_model=HistoryResponse)
def predictions(request: Request, ticker: str | None = Query(None, max_length=10), limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0), accounts=Depends(service)):
    return accounts.history(token(request), ticker=ticker, limit=limit, offset=offset)


@router.get("/admin/summary", response_model=SummaryResponse)
def summary(request: Request, accounts=Depends(service)):
    return accounts.admin_summary(token(request))


@router.get("/admin/users", response_model=UsersResponse)
def users(request: Request, q: str = Query("", max_length=100), status: str = Query("all", pattern="^(all|active|locked)$"), limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0), accounts=Depends(service)):
    return accounts.admin_users(token(request), query=q, status=status, limit=limit, offset=offset)


@router.patch("/admin/users/{user_id}/status", response_model=UserResponse)
def user_status(user_id: str, data: StatusInput, request: Request, accounts=Depends(authenticated_write)):
    return {"user": accounts.admin_status(token(request), user_id, data.status)}


@router.get("/admin/audit", response_model=AuditResponse)
def audit(request: Request, limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0), accounts=Depends(service)):
    return accounts.admin_audit(token(request), limit, offset)


@router.get("/users/me/customer", response_model=MyCustomerResponse)
def my_customer(request: Request, accounts=Depends(service)):
    return {"customer": accounts.my_customer(token(request))}


@router.get("/admin/customers", response_model=CustomersResponse)
def customers(request: Request, q: str = Query("", max_length=100), risk: str = Query("all", pattern="^(all|low|medium|high)$"),
              limit: int = Query(25, ge=1, le=100), offset: int = Query(0, ge=0), accounts=Depends(service)):
    return accounts.admin_customers(token(request), query=q, risk=risk, limit=limit, offset=offset)


# Static export must be registered before /{customer_code}.
@router.get("/admin/customers/export")
def export_customers(request: Request, q: str = Query("", max_length=100), risk: str = Query("all", pattern="^(all|low|medium|high)$"), accounts=Depends(service)):
    content = accounts.export_customers(token(request), query=q, risk=risk)
    return Response(content=content, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="stockinsight_customers.csv"'})


@router.get("/admin/customers/{customer_code}", response_model=CustomerAdmin)
def customer(customer_code: str, request: Request, accounts=Depends(service)):
    return accounts.admin_customer(token(request), customer_code)


@router.patch("/admin/customers/{customer_code}", response_model=CustomerAdmin)
def update_customer(customer_code: str, data: CustomerUpdate, request: Request, accounts=Depends(authenticated_write)):
    return accounts.update_customer(token(request), customer_code, data.model_dump())


@router.post("/admin/users/{user_id}/revoke-sessions", response_model=Message)
def revoke_sessions(user_id: str, request: Request, accounts=Depends(authenticated_write)):
    return accounts.admin_revoke_sessions(token(request), user_id)


@router.post("/admin/users/{user_id}/reset-password", response_model=Message)
def reset_user_password(user_id: str, data: AdminPasswordInput, request: Request, accounts=Depends(authenticated_write)):
    actor = accounts.require_admin(token(request))
    accounts.limit("admin-password-reset", actor["id"], 20, 300)
    return accounts.admin_reset_password(token(request), user_id, data.new_password)
