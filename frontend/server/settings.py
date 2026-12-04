"""Explicit local account storage and cookie boundary."""
from dataclasses import dataclass
import os
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class AuthSettings:
    database: Path
    origin: str = "http://127.0.0.1:8050"
    secure_cookie: bool = False
    session_seconds: int = 28800
    session_cookie: str = "asm_session"
    csrf_cookie: str = "asm_csrf"

    def __post_init__(self):
        parsed = urlsplit(self.origin)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.path or parsed.query or parsed.fragment or parsed.username:
            raise ValueError("ASM_PUBLIC_ORIGIN must be a plain origin without path or credentials")
        if not self.secure_cookie and (parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}):
            raise ValueError("Non-loopback deployments require HTTPS and secure cookies")
        if self.secure_cookie and parsed.scheme != "https":
            raise ValueError("Secure cookies require HTTPS")
        if not 60 <= self.session_seconds <= 86400:
            raise ValueError("Session duration must be between 60 and 86400 seconds")
        database = Path(self.database).absolute()
        if any(a.casefold() == "data" and b.casefold() == "processed" for a, b in zip(database.parts, database.parts[1:])):
            raise ValueError("Account storage cannot use the protected data directory")
        object.__setattr__(self, "database", database)

    @classmethod
    def from_env(cls):
        root = Path(__file__).absolute().parents[1]
        port = int(os.getenv("PORT", "8050"))
        return cls(database=Path(os.getenv("ASM_AUTH_DB", str(root / ".local" / "accounts.sqlite3"))),
                   origin=os.getenv("ASM_PUBLIC_ORIGIN", f"http://127.0.0.1:{port}").rstrip("/"),
                   secure_cookie=os.getenv("ASM_COOKIE_SECURE", "false").lower() in {"1", "true", "yes"},
                   session_seconds=int(os.getenv("ASM_SESSION_SECONDS", "28800")))
