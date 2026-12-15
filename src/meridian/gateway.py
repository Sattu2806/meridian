"""ASGI gateway in front of the MCP Streamable HTTP app.

- /healthz  liveness, no auth
- /readyz   readiness (database, schema version, market data freshness, audit chain), no auth, no secrets
- /metrics  Prometheus text, needs an admin key
- everything else: valid API key required (401 otherwise), request bodies capped, security headers added
"""

from __future__ import annotations

import json
import logging
import time

from . import db, governance, security
from .config import settings
from .market import load, quality
from .observability import event, metrics


async def _send(send, status: int, body: bytes, ctype: bytes = b"application/json", extra=()) -> None:
    headers = [(b"content-type", ctype), (b"cache-control", b"no-store"), *extra]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


def readiness() -> tuple[bool, dict]:
    cfg = settings()
    checks: dict = {}
    try:
        info = db.integrity(cfg.db_path)
        checks["database"] = info["integrity"] == "ok"
        checks["schema_current"] = info["schema_version"] == info["expected_version"]
        conn = db.connect(cfg.db_path)
        try:
            checks["audit_chain"] = governance.verify_audit(conn)["valid"]
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - readiness reports, never raises
        checks["database"] = False
        checks["error"] = type(exc).__name__
    try:
        q = quality(load())
        checks["market_data_fresh"] = not q["stale"]
        checks["market_data_as_of"] = q["as_of"]
    except Exception as exc:  # noqa: BLE001
        checks["market_data_fresh"] = False
        checks["error"] = type(exc).__name__
    ok = all(v for k, v in checks.items() if isinstance(v, bool))
    return ok, checks


def gauges() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        q = quality(load())
        out["market_data_age_business_days"] = q["age_business_days"]
    except Exception:  # noqa: BLE001
        pass
    try:
        conn = db.connect(settings().db_path)
        try:
            out["pending_proposals"] = conn.execute(
                "SELECT COUNT(*) FROM proposals WHERE status='pending_approval'"
            ).fetchone()[0]
            out["audit_entries"] = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        pass
    return out


_last_feed = 0.0


def _feed_auth_failure(had_token: bool) -> None:
    """Show refused connections in the desk's activity feed, at most one row a second so junk can't flood it."""
    global _last_feed
    t = time.monotonic()
    if t - _last_feed < 1.0:
        return
    _last_feed = t
    try:
        conn = db.connect(settings().db_path)
        try:
            conn.execute(
                "INSERT INTO tool_calls(ts,actor,tool,args,ms,ok,summary,role,via,gate) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    governance.now(),
                    "unknown caller",
                    "__unauthorized__",
                    "{}",
                    0,
                    0,
                    "401 Unauthorized: " + ("API key not recognised" if had_token else "no API key"),
                    "",
                    "http",
                    "auth",
                ),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 - the feed never breaks the gateway
        pass


class Gateway:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if path == "/healthz":
            return await _send(send, 200, b'{"status":"ok"}')
        if path == "/readyz":
            ok, checks = readiness()
            return await _send(send, 200 if ok else 503, json.dumps({"ready": ok, **checks}).encode())

        headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers") or []}
        token = security.bearer(headers)
        who = security.resolve(token) if token else None
        if who is None:
            metrics.inc("auth_failures")
            event("auth_failed", logging.WARNING, path=path, client=(scope.get("client") or ["?"])[0])
            _feed_auth_failure(bool(token))
            return await _send(send, 401, b'{"error":"unauthorized"}', extra=[(b"www-authenticate", b"Bearer")])
        if path == "/metrics":
            if not who.can("admin"):
                return await _send(send, 403, b'{"error":"forbidden"}')
            return await _send(send, 200, metrics.render(gauges()).encode(), b"text/plain; version=0.0.4")

        limit = settings().max_body_bytes
        try:
            if int(headers.get("content-length") or 0) > limit:
                return await _send(send, 413, b'{"error":"request body too large"}')
        except ValueError:
            return await _send(send, 400, b'{"error":"bad content-length"}')

        seen = 0

        async def capped_receive():
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > limit:
                    raise ValueError("request body too large")
            return msg

        async def secure_send(msg):
            if msg["type"] == "http.response.start":
                msg = {
                    **msg,
                    "headers": [
                        *msg.get("headers", []),
                        (b"x-content-type-options", b"nosniff"),
                        (b"x-frame-options", b"DENY"),
                        (b"referrer-policy", b"no-referrer"),
                    ],
                }
            await send(msg)

        await self.app(scope, capped_receive, secure_send)
