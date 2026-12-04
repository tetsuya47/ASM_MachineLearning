"""Account use cases. Every personal/admin operation revalidates server state."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from io import StringIO
import re
import secrets
import time
from uuid import uuid4
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError, InvalidHashError
from .storage import AccountStorage, fold_search
from .schemas import CustomerSeed, CustomerUpdate
from pydantic import ValidationError

TICKERS = frozenset({"VIC", "VHM", "VCB", "BID", "CTG", "TCB", "VPB", "MBB", "HPG", "GAS"})


class AccountError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message
        super().__init__(code)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def iso(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def public_user(row):
    return {key: row[key] for key in ("id", "username", "email", "display_name", "role", "status")} | {"created_at": iso(row["created_at"])}


def valid_password(value):
    if not isinstance(value, str) or not 12 <= len(value) <= 128:
        raise AccountError(422, "invalid_password", "Mật khẩu cần từ 12 đến 128 ký tự.")


def valid_email(value):
    if not isinstance(value, str) or len(value) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
        raise AccountError(422, "invalid_email", "Email không hợp lệ.")
    return value.casefold()


def valid_name(value):
    if not isinstance(value, str) or not 2 <= len(value.strip()) <= 60 or any(ord(c) < 32 for c in value):
        raise AccountError(422, "invalid_name", "Tên hiển thị cần từ 2 đến 60 ký tự.")
    return value.strip()


class AccountService:
    def __init__(self, settings, *, clock=time.time, hasher=None):
        self.settings = settings
        self.storage = AccountStorage(settings.database)
        self.clock = clock
        self.hasher = hasher or PasswordHasher()
        self._dummy_hash = self.hasher.hash(secrets.token_urlsafe(24))

    def initialize(self):
        self.storage.initialize()

    def _audit(self, db, actor, action, target=None, result="success"):
        db.execute("INSERT INTO audit VALUES (?,?,?,?,?,?)", (uuid4().hex, actor, action, target, self.clock(), result))

    def _principal(self, db, token, admin=False):
        if not isinstance(token, str) or not 20 <= len(token) <= 128:
            raise AccountError(401, "unauthenticated", "Vui lòng đăng nhập để tiếp tục.")
        row = db.execute("SELECT u.* FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=? AND s.expires_at>? AND u.status='active'",
                         (digest(token), self.clock())).fetchone()
        if row is None:
            raise AccountError(401, "session_expired", "Phiên đăng nhập không hợp lệ hoặc đã hết hạn.")
        if admin and row["role"] != "admin":
            raise AccountError(403, "forbidden", "Tài khoản không có quyền quản trị.")
        return row

    def current_user(self, token):
        with self.storage.connection() as db:
            return public_user(self._principal(db, token))

    def require_admin(self, token):
        with self.storage.connection() as db:
            return public_user(self._principal(db, token, admin=True))

    def verify_csrf(self, token, cookie, header):
        if not cookie or not header or not secrets.compare_digest(cookie, header):
            raise AccountError(403, "csrf_failed", "Yêu cầu không hợp lệ. Tải lại trang và thử lại.")
        with self.storage.connection() as db:
            self._principal(db, token)
            row = db.execute("SELECT csrf_hash FROM sessions WHERE token_hash=?", (digest(token),)).fetchone()
            if not row or not secrets.compare_digest(row["csrf_hash"], digest(header)):
                raise AccountError(403, "csrf_failed", "Yêu cầu không hợp lệ. Tải lại trang và thử lại.")

    def limit(self, kind, identity, count, window):
        now = self.clock()
        key = digest(f"{kind}:{identity}")
        blocked = False
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM rate_limits WHERE resets_at<=?", (now,))
            row = db.execute("SELECT * FROM rate_limits WHERE bucket=?", (key,)).fetchone()
            if row and row["attempts"] >= count:
                blocked = True
            elif row:
                db.execute("UPDATE rate_limits SET attempts=attempts+1 WHERE bucket=?", (key,))
            else:
                db.execute("INSERT INTO rate_limits VALUES (?,?,?)", (key, 1, now + window))
        if blocked:
            raise AccountError(429, "rate_limited", "Bạn thao tác quá nhiều lần. Vui lòng thử lại sau.")

    def _new_session(self, db, user_id):
        token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        now = self.clock()
        db.execute("DELETE FROM sessions WHERE expires_at<=?", (now,))
        db.execute("INSERT INTO sessions VALUES (?,?,?,?,?)", (digest(token), user_id, digest(csrf), now, now + self.settings.session_seconds))
        db.execute("DELETE FROM sessions WHERE user_id=? AND token_hash NOT IN (SELECT token_hash FROM sessions WHERE user_id=? ORDER BY created_at DESC,rowid DESC LIMIT 5)", (user_id, user_id))
        return token, csrf

    def login(self, identifier, password, client, previous=None):
        self.limit("login-ip", client, 30, 300)
        self.limit("login-identity", str(identifier).strip().casefold(), 10, 300)
        failed = False
        with self.storage.connection() as db:
            identity = str(identifier).strip().casefold()
            row = db.execute("SELECT * FROM users WHERE username=? OR email=?", (identity, identity)).fetchone()
            try:
                valid = self.hasher.verify(row["password_hash"] if row else self._dummy_hash, password)
            except (VerificationError, InvalidHashError):
                valid = False
            if not row or not valid or row["status"] != "active":
                self._audit(db, None, "login_failed", result="denied")
                failed = True
            else:
                if self.hasher.check_needs_rehash(row["password_hash"]):
                    db.execute("UPDATE users SET password_hash=? WHERE id=?", (self.hasher.hash(password), row["id"]))
                if previous:
                    db.execute("DELETE FROM sessions WHERE token_hash=?", (digest(previous),))
                token, csrf = self._new_session(db, row["id"])
                self._audit(db, row["id"], "login", row["id"])
                result = (public_user(row), token, csrf)
        if failed:
            raise AccountError(401, "invalid_credentials", "Email/tên đăng nhập hoặc mật khẩu không đúng.")
        return result

    def logout(self, token):
        with self.storage.connection() as db:
            user = self._principal(db, token)
            db.execute("DELETE FROM sessions WHERE token_hash=?", (digest(token),))
            self._audit(db, user["id"], "logout", user["id"])

    def register(self, email, password, name, client):
        self.limit("register", client, 5, 3600)
        email, name = valid_email(email.strip()), valid_name(name)
        valid_password(password)
        password_hash = self.hasher.hash(password)
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM users WHERE email=? OR username=?", (email, email)).fetchone():
                raise AccountError(409, "account_unavailable", "Không thể đăng ký bằng thông tin này. Thử đăng nhập hoặc liên hệ quản trị viên.")
            user_id = uuid4().hex
            db.execute("INSERT INTO users VALUES (?,?,?,?,?,?,?,?)", (user_id, email, email, name, password_hash, "user", "active", self.clock()))
            self._audit(db, user_id, "register", user_id)
            return public_user(db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone())

    def update_profile(self, token, name):
        name = valid_name(name)
        with self.storage.connection() as db:
            user = self._principal(db, token)
            db.execute("UPDATE users SET display_name=? WHERE id=?", (name, user["id"]))
            self._audit(db, user["id"], "profile_updated", user["id"])
            return public_user(db.execute("SELECT * FROM users WHERE id=?", (user["id"],)).fetchone())

    def change_password(self, token, current, new, client):
        self.limit("password-change", client, 10, 300)
        valid_password(new)
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            user = self._principal(db, token)
            try:
                valid = self.hasher.verify(user["password_hash"], current)
            except (VerificationError, InvalidHashError):
                valid = False
            if not valid:
                raise AccountError(400, "invalid_current_password", "Mật khẩu hiện tại không đúng.")
            if current == new:
                raise AccountError(422, "password_unchanged", "Mật khẩu mới cần khác mật khẩu hiện tại.")
            db.execute("UPDATE users SET password_hash=? WHERE id=?", (self.hasher.hash(new), user["id"]))
            db.execute("DELETE FROM sessions WHERE user_id=?", (user["id"],))
            self._audit(db, user["id"], "password_changed", user["id"])

    def watchlist(self, token, tickers=None):
        if tickers is not None and (not isinstance(tickers, list) or len(tickers) > 10 or any(t not in TICKERS for t in tickers)):
            raise AccountError(422, "invalid_tickers", "Danh sách cổ phiếu không hợp lệ.")
        with self.storage.connection() as db:
            user = self._principal(db, token)
            if tickers is not None:
                saved = list(dict.fromkeys(tickers))
                db.execute("INSERT INTO watchlists VALUES (?,?) ON CONFLICT(user_id) DO UPDATE SET tickers=excluded.tickers", (user["id"], json.dumps(saved)))
                self._audit(db, user["id"], "watchlist_updated", user["id"])
                return saved
            row = db.execute("SELECT tickers FROM watchlists WHERE user_id=?", (user["id"],)).fetchone()
            return json.loads(row["tickers"]) if row else ["HPG", "VCB", "VIC"]

    def save_prediction(self, token, result):
        # Only server-generated service results call this method; there is no client import endpoint.
        if result.get("ticker") not in TICKERS or result.get("predicted_label") not in (0, 1):
            raise AccountError(422, "invalid_prediction", "Kết quả dự báo không hợp lệ.")
        with self.storage.connection() as db:
            user = self._principal(db, token)
            db.execute("INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?)", (result["ui_request_id"], user["id"], result["ticker"], self.clock(), json.dumps(result, ensure_ascii=False)))
            self._audit(db, user["id"], "prediction_created", result["ui_request_id"])

    def history(self, token, *, ticker=None, limit=50, offset=0):
        if ticker and ticker not in TICKERS:
            raise AccountError(422, "invalid_ticker", "Mã cổ phiếu không hợp lệ.")
        with self.storage.connection() as db:
            user = self._principal(db, token)
            where = "user_id=?" + (" AND ticker=?" if ticker else "")
            params = (user["id"], ticker) if ticker else (user["id"],)
            rows = db.execute(f"SELECT payload FROM predictions WHERE {where} ORDER BY created_at DESC,rowid DESC LIMIT ? OFFSET ?", (*params, min(max(limit, 1), 200), max(0, offset))).fetchall()
            total = db.execute(f"SELECT count(*) FROM predictions WHERE {where}", params).fetchone()[0]
            return {"items": [json.loads(r["payload"]) for r in rows], "total": total}

    def admin_users(self, token, *, query="", status="all", limit=20, offset=0):
        with self.storage.connection() as db:
            self._principal(db, token, admin=True)
            pattern = "%" + query[:100].casefold().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            where = "(username LIKE ? ESCAPE '\\' OR email LIKE ? ESCAPE '\\' OR display_name LIKE ? ESCAPE '\\')"
            params = [pattern] * 3
            if status in {"active", "locked"}:
                where += " AND status=?"
                params.append(status)
            rows = db.execute(f"SELECT * FROM users WHERE {where} ORDER BY created_at,id LIMIT ? OFFSET ?", (*params, min(max(limit, 1), 100), max(offset, 0))).fetchall()
            total = db.execute(f"SELECT count(*) FROM users WHERE {where}", params).fetchone()[0]
            return {"items": [public_user(row) for row in rows], "total": total}

    def admin_status(self, token, target_id, status):
        if status not in {"active", "locked"}:
            raise AccountError(422, "invalid_status", "Trạng thái không hợp lệ.")
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            actor = self._principal(db, token, admin=True)
            target = db.execute("SELECT * FROM users WHERE id=?", (target_id,)).fetchone()
            if not target:
                raise AccountError(404, "user_not_found", "Không tìm thấy tài khoản.")
            if status == "locked" and target["id"] == actor["id"]:
                raise AccountError(409, "self_lock_denied", "Bạn không thể tự khóa tài khoản đang sử dụng.")
            if status == "locked" and target["role"] == "admin" and db.execute("SELECT count(*) FROM users WHERE role='admin' AND status='active'").fetchone()[0] <= 1:
                raise AccountError(409, "last_admin", "Không thể khóa quản trị viên hoạt động cuối cùng.")
            db.execute("UPDATE users SET status=? WHERE id=?", (status, target_id))
            if status == "locked":
                db.execute("DELETE FROM sessions WHERE user_id=?", (target_id,))
            self._audit(db, actor["id"], "user_locked" if status == "locked" else "user_unlocked", target_id)
            return public_user(db.execute("SELECT * FROM users WHERE id=?", (target_id,)).fetchone())

    def admin_summary(self, token):
        with self.storage.connection() as db:
            self._principal(db, token, admin=True)
            return {"total_users": db.execute("SELECT count(*) FROM users").fetchone()[0],
                    "active_users": db.execute("SELECT count(*) FROM users WHERE status='active'").fetchone()[0],
                    "predictions": db.execute("SELECT count(*) FROM predictions").fetchone()[0],
                    "total_customers": db.execute("SELECT count(*) FROM customer_profiles").fetchone()[0],
                    "sample_customers": db.execute("SELECT count(*) FROM customer_profiles WHERE is_sample=1").fetchone()[0],
                    "measured_at": iso(self.clock()), "prediction_success_rate": None}

    def admin_audit(self, token, limit=50, offset=0):
        with self.storage.connection() as db:
            self._principal(db, token, admin=True)
            rows = db.execute("SELECT a.*,u.username actor FROM audit a LEFT JOIN users u ON u.id=a.actor_id ORDER BY a.occurred_at DESC,a.rowid DESC LIMIT ? OFFSET ?", (min(max(limit, 1), 100), max(offset, 0))).fetchall()
            return {"items": [{"id": r["id"], "actor": r["actor"] or "Khách", "action": r["action"], "target_id": r["target_id"], "occurred_at": iso(r["occurred_at"]), "result": r["result"]} for r in rows],
                    "total": db.execute("SELECT count(*) FROM audit").fetchone()[0]}

    def seed_csv(self, path):
        # Explicit offline operation; never reachable through an HTTP request.
        with open(path, encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 21 or {r.get("username") for r in rows} != {"admin", *[f"user{i:02d}" for i in range(1, 21)]}:
            raise ValueError("Expected the approved roster of 1 admin and 20 users")
        prepared = []
        for r in rows:
            expected_role = "admin" if r["username"] == "admin" else "user"
            if r.get("role") != expected_role:
                raise ValueError("Roster roles do not match the approved roles")
            valid_password(r.get("password"))
            email = valid_email(r["email"].strip())
            prepared.append((uuid4().hex, r["username"], email, "Quản trị viên" if expected_role == "admin" else f"Người dùng {r['username'][-2:]}",
                             self.hasher.hash(r["password"]), expected_role, "active", self.clock()))
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT count(*) FROM users").fetchone()[0]:
                raise ValueError("Account database must be empty; existing accounts are never overwritten")
            db.executemany("INSERT INTO users VALUES (?,?,?,?,?,?,?,?)", prepared)
            self._audit(db, None, "accounts_seeded", result="21_accounts")
        return {"admin": 1, "users": 20}

    @staticmethod
    def _customer_fields(data):
        try:
            fields = CustomerUpdate.model_validate(data).model_dump()
        except ValidationError:
            raise AccountError(422, "invalid_customer", "Thông tin hồ sơ khách hàng không hợp lệ.") from None
        for key in ("full_name", "city", "occupation"):
            fields[key] = fields[key].strip()
            if len(fields[key]) < 2 or any(ord(c) < 32 for c in fields[key]):
                raise AccountError(422, "invalid_customer", "Tên, địa phương và nghề nghiệp không được để trống hoặc chứa ký tự điều khiển.")
        fields["interested_sectors"] = list(dict.fromkeys(fields["interested_sectors"]))
        fields["notes"] = fields["notes"].strip()
        return fields

    def seed_customer_profiles(self):
        """Explicit, idempotent offline import of bundled fictional profiles."""
        document = json.loads(Path(__file__).with_name("sample_customers.json").read_text(encoding="utf-8"))
        rows = [CustomerSeed.model_validate(r).model_dump() for r in document["customers"]]
        if document.get("is_sample") is not True or document.get("source_version") != "customer-demo-v1" or len(rows) != 20:
            raise ValueError("Invalid sample customer dataset")
        if {r["username"] for r in rows} != {f"user{i:02d}" for i in range(1, 21)}:
            raise ValueError("Customer dataset must match the approved 20 usernames")
        prepared = []
        for row in rows:
            if row["customer_code"] != f"KH{int(row['username'][-2:]):04d}" or any(t not in TICKERS for t in row["initial_watchlist"]):
                raise ValueError("Invalid sample code or ticker")
            data = {k: v for k, v in row.items() if k not in {"username", "customer_code", "initial_watchlist"}}
            prepared.append((row, self._customer_fields(data | {"expected_version": 1})))
        inserted = 0
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            owners = {r["username"]: r["id"] for r in db.execute("SELECT id,username FROM users WHERE role='user'").fetchall()}
            if any(row["username"] not in owners for row, _ in prepared):
                raise AccountError(409, "missing_sample_accounts", "Cần có đủ user01–user20 trước khi nạp hồ sơ mẫu.")
            now = self.clock()
            for row, data in prepared:
                owner = owners[row["username"]]
                result = db.execute("INSERT OR IGNORE INTO customer_profiles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (owner, row["customer_code"], data["full_name"], data["city"], data["occupation"], data["experience_level"],
                     data["investment_goal"], data["risk_tolerance"], json.dumps(data["interested_sectors"], ensure_ascii=False),
                     data["notes"], 1, document["source_version"], 1, now, now))
                if result.rowcount:
                    inserted += 1
                    db.execute("INSERT OR IGNORE INTO watchlists VALUES (?,?)", (owner, json.dumps(row["initial_watchlist"])))
            if inserted:
                self._audit(db, None, "customer_profiles_seeded", result=f"inserted:{inserted}")
        return {"inserted": inserted, "preserved": 20 - inserted, "is_sample": True}

    def _customer_record(self, db, row, admin=False):
        fields = {key: row[key] for key in ("customer_code", "full_name", "city", "occupation", "experience_level",
                  "investment_goal", "risk_tolerance", "source_version", "version")}
        fields |= {"is_sample": bool(row["is_sample"]), "interested_sectors": json.loads(row["interested_sectors"]),
                   "created_at": iso(row["created_at"]), "updated_at": iso(row["updated_at"])}
        if admin:
            owner = db.execute("SELECT username,email,status FROM users WHERE id=?", (row["user_id"],)).fetchone()
            watch = db.execute("SELECT tickers FROM watchlists WHERE user_id=?", (row["user_id"],)).fetchone()
            fields |= {"user_id": row["user_id"], "username": owner["username"], "email": owner["email"],
                       "account_status": owner["status"], "notes": row["notes"],
                       "watchlist": json.loads(watch["tickers"]) if watch else ["HPG", "VCB", "VIC"],
                       "prediction_count": db.execute("SELECT count(*) FROM predictions WHERE user_id=?", (row["user_id"],)).fetchone()[0],
                       "active_sessions": db.execute("SELECT count(*) FROM sessions WHERE user_id=? AND expires_at>?", (row["user_id"], self.clock())).fetchone()[0]}
        return fields

    def my_customer(self, token):
        with self.storage.connection() as db:
            owner = self._principal(db, token)
            row = db.execute("SELECT * FROM customer_profiles WHERE user_id=?", (owner["id"],)).fetchone()
            return self._customer_record(db, row) if row else None

    def admin_customers(self, token, *, query="", risk="all", limit=25, offset=0):
        if risk not in {"all", "low", "medium", "high"}:
            raise AccountError(422, "invalid_risk", "Mức khẩu vị rủi ro không hợp lệ.")
        with self.storage.connection() as db:
            self._principal(db, token, admin=True)
            pattern = "%" + fold_search(query[:100].strip()).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            where = "(vi_fold(p.customer_code) LIKE ? ESCAPE '\\' OR vi_fold(p.full_name) LIKE ? ESCAPE '\\' OR vi_fold(p.city) LIKE ? ESCAPE '\\' OR vi_fold(u.username) LIKE ? ESCAPE '\\' OR vi_fold(u.email) LIKE ? ESCAPE '\\')"
            params = [pattern] * 5
            if risk != "all":
                where += " AND p.risk_tolerance=?"
                params.append(risk)
            join = "FROM customer_profiles p JOIN users u ON u.id=p.user_id WHERE " + where
            rows = db.execute("SELECT p.* " + join + " ORDER BY p.customer_code LIMIT ? OFFSET ?", (*params, min(max(limit, 1), 1000), max(offset, 0))).fetchall()
            total = db.execute("SELECT count(*) " + join, params).fetchone()[0]
            return {"items": [self._customer_record(db, row, admin=True) for row in rows], "total": total}

    def admin_customer(self, token, customer_code):
        with self.storage.connection() as db:
            self._principal(db, token, admin=True)
            row = db.execute("SELECT * FROM customer_profiles WHERE customer_code=?", (customer_code,)).fetchone()
            if not row:
                raise AccountError(404, "customer_not_found", "Không tìm thấy hồ sơ khách hàng.")
            return self._customer_record(db, row, admin=True)

    def update_customer(self, token, customer_code, data):
        # Check privilege before validating a submitted record or returning its state.
        self.require_admin(token)
        data = self._customer_fields(data)
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            actor = self._principal(db, token, admin=True)
            row = db.execute("SELECT * FROM customer_profiles WHERE customer_code=?", (customer_code,)).fetchone()
            if not row:
                raise AccountError(404, "customer_not_found", "Không tìm thấy hồ sơ khách hàng.")
            if row["version"] != data["expected_version"]:
                raise AccountError(409, "customer_conflict", "Hồ sơ đã được thay đổi. Đóng và mở lại hồ sơ trước khi lưu.")
            db.execute("UPDATE customer_profiles SET full_name=?,city=?,occupation=?,experience_level=?,investment_goal=?,risk_tolerance=?,interested_sectors=?,notes=?,version=version+1,updated_at=? WHERE customer_code=?",
                (data["full_name"], data["city"], data["occupation"], data["experience_level"], data["investment_goal"], data["risk_tolerance"],
                 json.dumps(data["interested_sectors"], ensure_ascii=False), data["notes"], self.clock(), customer_code))
            self._audit(db, actor["id"], "customer_updated", customer_code)
            return self._customer_record(db, db.execute("SELECT * FROM customer_profiles WHERE customer_code=?", (customer_code,)).fetchone(), admin=True)

    def admin_revoke_sessions(self, token, target_id):
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            actor = self._principal(db, token, admin=True)
            target = db.execute("SELECT id,role FROM users WHERE id=?", (target_id,)).fetchone()
            if not target:
                raise AccountError(404, "user_not_found", "Không tìm thấy tài khoản.")
            if target["role"] != "user":
                raise AccountError(409, "user_only", "Chức năng này dành cho tài khoản người dùng.")
            count = db.execute("DELETE FROM sessions WHERE user_id=?", (target_id,)).rowcount
            self._audit(db, actor["id"], "sessions_revoked", target_id)
            return {"message": f"Đã thu hồi {count} phiên của tài khoản."}

    def admin_user_details(self, token, target_id):
        with self.storage.connection() as db:
            self._principal(db, token, admin=True)
            row = db.execute("SELECT * FROM users WHERE id=?", (target_id,)).fetchone()
            if not row:
                raise AccountError(404, "user_not_found", "Không tìm thấy tài khoản.")
            return public_user(row)

    def admin_reset_password(self, token, target_id, password):
        self.require_admin(token)
        valid_password(password)
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            actor = self._principal(db, token, admin=True)
            target = db.execute("SELECT id,role FROM users WHERE id=?", (target_id,)).fetchone()
            if not target:
                raise AccountError(404, "user_not_found", "Không tìm thấy tài khoản.")
            if target["role"] != "user":
                raise AccountError(409, "user_only", "Chỉ đặt lại mật khẩu người dùng; admin tự đổi mật khẩu trong hồ sơ.")
            db.execute("UPDATE users SET password_hash=? WHERE id=?", (self.hasher.hash(password), target_id))
            db.execute("DELETE FROM sessions WHERE user_id=?", (target_id,))
            self._audit(db, actor["id"], "admin_password_reset", target_id)
            return {"message": "Đã đặt lại mật khẩu và thu hồi mọi phiên của người dùng. Mật khẩu mới không được gửi qua email."}

    def export_customers(self, token, *, query="", risk="all"):
        result = self.admin_customers(token, query=query, risk=risk, limit=1000)
        if result["total"] > 1000:
            raise AccountError(422, "export_too_large", "Hãy lọc danh sách xuống tối đa 1000 hồ sơ trước khi xuất.")
        output = StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(["Mã KH", "Họ tên", "Tài khoản", "Email", "Địa phương", "Nghề nghiệp", "Kinh nghiệm", "Mục tiêu", "Khẩu vị rủi ro", "Ngành quan tâm", "Nguồn"])
        def safe(value):
            value = str(value)
            return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n")) else value
        for r in result["items"]:
            writer.writerow([safe(v) for v in (r["customer_code"], r["full_name"], r["username"], r["email"], r["city"], r["occupation"],
                r["experience_level"], r["investment_goal"], r["risk_tolerance"], " / ".join(r["interested_sectors"]), "Dữ liệu mẫu" if r["is_sample"] else "Đã nhập")])
        with self.storage.connection() as db:
            actor = self._principal(db, token, admin=True)
            self._audit(db, actor["id"], "customers_exported", result=f"rows:{result['total']}")
        return "\ufeff" + output.getvalue()
