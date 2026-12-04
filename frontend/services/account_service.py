"""Dash request bridge. Browser stores never establish identity or permission."""
from flask import current_app, has_request_context, request


def accounts():
    return current_app.extensions.get("asm_accounts") if has_request_context() else None


def session_token():
    service = accounts()
    return request.cookies.get(service.settings.session_cookie) if service else None


def current_user():
    service = accounts()
    if not service:
        return None
    from frontend.server.service import AccountError
    try:
        return service.current_user(session_token())
    except AccountError:
        return None


def persist_watchlist(tickers):
    service = accounts()
    if current_user():
        return service.watchlist(session_token(), tickers)
    return tickers
