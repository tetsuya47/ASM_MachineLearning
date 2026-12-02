"""DNSE LightSpeed REST authentication helpers.

The endpoint-specific X-Aux-Date signing format follows DNSE's published
HTTP Signature guide at
https://developers.dnse.com.vn/docs/guide/intro/authentication/ . This module
does not load credentials from files or log signing inputs/secrets.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import format_datetime
from urllib.parse import urlsplit

from asm_ml.core.errors import ProviderError


@dataclass(frozen=True, slots=True)
class DNSECredentials:
    api_key: str
    api_secret: str

    def __post_init__(self) -> None:
        for name in ("api_key", "api_secret"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ProviderError(
                    "DNSE_CREDENTIALS_INVALID",
                    "DNSE API credentials must be non-empty trimmed strings.",
                    provider_id="dnse",
                )
        if (not self.api_key.isascii()
                or any(ord(char) < 0x21 or ord(char) > 0x7E for char in self.api_key)
                or re.search(r'["\\,]', self.api_key)):
            raise ProviderError(
                "DNSE_CREDENTIALS_INVALID",
                "DNSE API key contains characters invalid in the signature header.",
                provider_id="dnse",
            )

    @classmethod
    def from_environment(cls, environ=None) -> "DNSECredentials":
        """Read the two approved variables without echoing either value."""
        import os

        values = os.environ if environ is None else environ
        api_key = values.get("DNSE_API_KEY")
        api_secret = values.get("DNSE_API_SECRET")
        missing = [
            name for name, value in (
                ("DNSE_API_KEY", api_key), ("DNSE_API_SECRET", api_secret)
            ) if not isinstance(value, str) or not value.strip()
        ]
        if missing:
            raise ProviderError(
                "DNSE_CREDENTIALS_MISSING",
                "Missing required DNSE environment variable(s): " + ", ".join(missing),
                provider_id="dnse",
            )
        return cls(api_key, api_secret)


def format_dnse_date(value: datetime) -> str:
    """Format a timezone-aware timestamp as RFC 1123 UTC (`+0000`)."""
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("DNSE signing date must be timezone-aware")
    return format_datetime(value.astimezone(timezone.utc), usegmt=False)


def new_nonce() -> str:
    """Return a fresh UUID4 nonce as 32 lowercase hex characters."""
    return uuid.uuid4().hex


def _validate_canonical_path(canonical_path: str) -> None:
    """Require the path-only canonical target; query belongs to the outgoing URL."""
    if not isinstance(canonical_path, str) or not canonical_path.startswith("/"):
        raise ValueError("canonical_path must be an absolute URL path")
    parsed = urlsplit(canonical_path)
    if (parsed.scheme or parsed.netloc or parsed.query or parsed.fragment
            or parsed.path != canonical_path):
        raise ValueError("canonical_path must contain only the URL path")


def build_signing_string(
    method: str,
    canonical_path: str,
    date_header: str,
    nonce: str,
    *,
    date_header_name: str = "x-aux-date",
) -> str:
    """Build signing text from the canonical URL path, excluding query parameters."""
    _validate_canonical_path(canonical_path)
    if not isinstance(method, str) or not re.fullmatch(r"[A-Za-z]+", method):
        raise ValueError("method must contain only ASCII letters")
    if not isinstance(date_header, str) or not date_header.strip():
        raise ValueError("date_header is required")
    if not isinstance(date_header_name, str) or date_header_name.lower() != "x-aux-date":
        raise ValueError("the DNSE OHLC endpoint requires X-Aux-Date signing")
    if not isinstance(nonce, str) or re.fullmatch(r"[0-9a-f]{32}", nonce) is None:
        raise ValueError("nonce must be 32 lowercase hexadecimal characters")
    return (
        f"(request-target): {method.lower()} {canonical_path}\n"
        f"{date_header_name.lower()}: {date_header}\n"
        f"nonce: {nonce}"
    )


def signature_digest(api_secret: str, signing_string: str) -> str:
    """HMAC-SHA256, Base64, then percent-encode only Base64 special chars."""
    if not isinstance(api_secret, str) or not api_secret:
        raise ValueError("api_secret is required")
    digest = hmac.new(
        api_secret.encode("utf-8"), signing_string.encode("utf-8"), hashlib.sha256
    ).digest()
    encoded = base64.b64encode(digest).decode("ascii")
    return encoded.replace("+", "%2B").replace("/", "%2F").replace("=", "%3D")


def build_auth_headers(
    credentials: DNSECredentials,
    method: str,
    canonical_path: str,
    *,
    now: datetime,
    nonce: str | None = None,
    api_version: str = "2026-07-23",
    date_header_name: str = "x-aux-date",
) -> dict[str, str]:
    """Create per-request headers signed over a path-only target.

    Query parameters remain on the outgoing URL and are deliberately excluded
    from the canonical signing path. Date, nonce, and signature are per-request.
    """
    if not isinstance(credentials, DNSECredentials):
        raise TypeError("credentials must be DNSECredentials")
    if not isinstance(api_version, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", api_version):
        raise ValueError("api_version must use YYYY-MM-DD format")
    date_header = format_dnse_date(now)
    request_nonce = new_nonce() if nonce is None else nonce
    signing_string = build_signing_string(
        method, canonical_path, date_header, request_nonce,
        date_header_name=date_header_name,
    )
    encoded_signature = signature_digest(credentials.api_secret, signing_string)
    signature_header = (
        "Signature "
        f'keyId="{credentials.api_key}",'
        'algorithm="hmac-sha256",'
        f'headers="(request-target) {date_header_name.lower()}",'
        f'signature="{encoded_signature}",'
        f'nonce="{request_nonce}"'
    )
    headers = {
        "X-Api-Key": credentials.api_key,
        "X-Signature": signature_header,
        "X-Aux-Date": date_header,
        "Accept": "application/json",
    }
    if api_version:
        headers["version"] = api_version
    return headers


__all__ = [
    "DNSECredentials", "format_dnse_date", "new_nonce", "build_signing_string",
    "signature_digest", "build_auth_headers",
]
