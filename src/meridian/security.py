"""Identity, authorisation and rate limiting.

Every request runs as a `Principal`: over HTTP it comes from the API key in `Authorization: Bearer`, over
stdio from MERIDIAN_ACTOR / MERIDIAN_ROLE. Roles are ordered: viewer (read tools) < trader (proposals,
approvals with a human's code, reports) < admin (market data refresh, demo reset). Keys are stored as
SHA-256 hashes; the plaintext is shown once at creation.
"""

from __future__ import annotations

import contextvars
import hashlib
import hmac
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any

from . import db
from .config import ROLES, settings
from .governance import audit, now

RANK = {r: i for i, r in enumerate(ROLES)}
KEY_PREFIX = "mrd_"


@dataclass(frozen=True)
class Principal:
    name: str
    role: str
    via: str  # "stdio" | "api_key" | "env_token"

    def can(self, role: str) -> bool:
        return RANK[self.role] >= RANK[role]


_current: contextvars.ContextVar[Principal | None] = contextvars.ContextVar("meridian_principal", default=None)


def current() -> Principal:
    p = _current.get()
    if p is not None:
        return p
    cfg = settings()
    return Principal(cfg.actor, cfg.role, "stdio")


class AuthError(Exception):
    pass


# ---- API keys ---------------------------------------------------------------------------------------------
def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_key(conn: sqlite3.Connection, name: str, role: str, by: str = "operator") -> str:
    if role not in ROLES:
        raise ValueError(f"role must be one of {', '.join(ROLES)}")
    if not name or len(name) > 64 or not all(ch.isalnum() or ch in "-_." for ch in name):
        raise ValueError("name: 1-64 characters, letters, digits, '-', '_' or '.'")
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    kid = secrets.token_hex(4)
    conn.execute(
        "INSERT INTO api_keys(id,name,role,key_hash,created_at) VALUES (?,?,?,?,?)",
        (kid, name, role, _hash(key), now()),
    )
    audit(conn, by, "api_key_created", name, {"id": kid, "role": role})
    return key


def revoke_key(conn: sqlite3.Connection, name: str, by: str = "operator") -> bool:
    cur = conn.execute("UPDATE api_keys SET revoked_at=? WHERE name=? AND revoked_at IS NULL", (now(), name))
    if cur.rowcount:
        audit(conn, by, "api_key_revoked", name, {})
        _cache.clear()
    return bool(cur.rowcount)


def list_keys(conn: sqlite3.Connection) -> list[dict]:
    return [
        dict(r)
        for r in conn.execute("SELECT id,name,role,created_at,last_used_at,revoked_at FROM api_keys ORDER BY name")
    ]


_cache: dict[str, tuple[float, Principal | None]] = {}
_CACHE_TTL = 30.0  # seconds; revocation via CLI in another process takes effect within this window


def resolve(token: str) -> Principal | None:
    """Principal for a bearer token, or None. Constant-time for the legacy env token."""
    cfg = settings()
    if cfg.api_token and hmac.compare_digest(token.encode(), cfg.api_token.encode()):
        return Principal("env-token", "admin", "env_token")
    if not token.startswith(KEY_PREFIX):
        return None
    h = _hash(token)
    hit = _cache.get(h)
    if hit and time.monotonic() - hit[0] < _CACHE_TTL:
        return hit[1]
    conn = db.connect(cfg.db_path)
    try:
        row = conn.execute("SELECT name, role FROM api_keys WHERE key_hash=? AND revoked_at IS NULL", (h,)).fetchone()
        if row:
            conn.execute("UPDATE api_keys SET last_used_at=? WHERE key_hash=?", (now(), h))
            conn.commit()
    finally:
        conn.close()
    p = Principal(row["name"], row["role"], "api_key") if row else None
    _cache[h] = (time.monotonic(), p)
    return p


def bearer(headers: Any) -> str:
    if not headers:
        return ""
    auth = headers.get("authorization") or headers.get("Authorization") or ""
    return auth[7:].strip() if auth[:7].lower() == "bearer " else ""


# ---- rate limiting ----------------------------------------------------------------------------------------
class RateLimiter:
    """Token bucket per (principal, bucket). In-process: run one server process per key set, or front it
    with a shared limiter if you scale horizontally."""

    def __init__(self) -> None:
        self._b: dict[tuple[str, str], tuple[float, float]] = {}
        self._lock = threading.Lock()

    def take(self, who: str, bucket: str, per_min: int) -> float:
        """Consume one token. Returns 0 if allowed, else seconds until the next token."""
        rate = per_min / 60.0
        with self._lock:
            t = time.monotonic()
            tokens, last = self._b.get((who, bucket), (float(per_min), t))
            tokens = min(float(per_min), tokens + (t - last) * rate)
            if tokens >= 1:
                self._b[(who, bucket)] = (tokens - 1, t)
                return 0.0
            self._b[(who, bucket)] = (tokens, t)
            return (1 - tokens) / rate

    def reset(self) -> None:
        with self._lock:
            self._b.clear()


limiter = RateLimiter()


# ---- MCP middleware -----------------------------------------------------------------------------------------
def _headers(ctx) -> Any:
    """HTTP request headers for this message, or None on stdio / in-memory transports."""
    req = getattr(ctx, "request", None)
    h = getattr(req, "headers", None)
    if h is not None:
        return h
    try:
        return ctx.headers  # newer transports expose them on the context directly
    except AttributeError:
        return None


class IdentityMiddleware:
    """Binds the caller's Principal for the whole request and hides tools the role cannot call."""

    def __init__(self, required_role: dict[str, str], on_list=None):
        self.required_role = required_role
        self.on_list = on_list  # called with the number of tools this caller may see

    async def __call__(self, ctx, call_next):
        headers = _headers(ctx)
        token = bearer(headers)
        p = resolve(token) if token else None
        if p is None and headers is not None:
            # HTTP without a valid key never reaches here when the gateway is in front; fail closed anyway.
            from mcp.shared.exceptions import MCPError

            raise MCPError(-32001, "Unauthorized: missing or invalid API key")
        reset_token = _current.set(p) if p else None
        try:
            result = await call_next(ctx)
            if ctx.method == "tools/list" and result is not None:
                result = self._filter(result)
                if self.on_list:
                    tools = result.get("tools") if isinstance(result, dict) else getattr(result, "tools", None)
                    if isinstance(tools, list):
                        self.on_list(len(tools))
            return result
        finally:
            if reset_token is not None:
                _current.reset(reset_token)

    def _filter(self, result):
        me = current()

        def ok(t) -> bool:
            name = t.get("name") if isinstance(t, dict) else t.name
            return me.can(self.required_role.get(name, "admin"))

        if isinstance(result, dict) and isinstance(result.get("tools"), list):
            return {**result, "tools": [t for t in result["tools"] if ok(t)]}
        if hasattr(result, "tools"):
            return result.model_copy(update={"tools": [t for t in result.tools if ok(t)]})
        return result
