"""SQLite persistence; no market data, model artifacts or dataset access."""
from contextlib import contextmanager
import sqlite3
import unicodedata


def fold_search(value):
    normalized = unicodedata.normalize("NFKD", str(value or "")).casefold().replace("đ", "d")
    return "".join(c for c in normalized if not unicodedata.combining(c))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
 id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL COLLATE NOCASE,
 email TEXT UNIQUE NOT NULL COLLATE NOCASE, display_name TEXT NOT NULL,
 password_hash TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('admin','user')),
 status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','locked')),
 created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
 token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
 csrf_hash TEXT NOT NULL, created_at REAL NOT NULL, expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_user ON sessions(user_id);
CREATE TABLE IF NOT EXISTS rate_limits (
 bucket TEXT PRIMARY KEY, attempts INTEGER NOT NULL, resets_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS watchlists (
 user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE, tickers TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
 id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
 ticker TEXT NOT NULL, created_at REAL NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS predictions_user ON predictions(user_id,created_at DESC);
CREATE TABLE IF NOT EXISTS audit (
 id TEXT PRIMARY KEY, actor_id TEXT, action TEXT NOT NULL, target_id TEXT,
 occurred_at REAL NOT NULL, result TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS customer_profiles (
 user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
 customer_code TEXT UNIQUE NOT NULL, full_name TEXT NOT NULL, city TEXT NOT NULL,
 occupation TEXT NOT NULL, experience_level TEXT NOT NULL,
 investment_goal TEXT NOT NULL, risk_tolerance TEXT NOT NULL,
 interested_sectors TEXT NOT NULL, notes TEXT NOT NULL DEFAULT '',
 is_sample INTEGER NOT NULL CHECK(is_sample IN (0,1)), source_version TEXT NOT NULL,
 version INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL, updated_at REAL NOT NULL
);
"""


class AccountStorage:
    def __init__(self, path):
        self.path = path

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.create_function("vi_fold", 1, fold_search, deterministic=True)
        db.execute("PRAGMA foreign_keys = ON")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
