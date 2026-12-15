"""Production controls: roles, rate limits, idempotency, approval channel, data guards, gateway, storage."""

import dataclasses
import json
import sqlite3

import pytest
from mcp import Client

from meridian import db, security
from meridian import market as mk
from meridian.__main__ import main as cli
from meridian.config import ConfigError, Settings
from meridian.gateway import Gateway
from meridian.server import mcp

pytestmark = pytest.mark.anyio


def ok(r):
    assert not r.is_error, r.content[0].text
    return r.structured_content


def err(r) -> str:
    assert r.is_error
    return r.content[0].text


async def test_roles_hide_and_deny(db_path, monkeypatch):
    monkeypatch.setenv("MERIDIAN_ROLE", "viewer")
    async with Client(mcp) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert len(names) == 16 and "propose_rebalance" not in names and "refresh_market_data" not in names
        assert "Permission denied" in err(await c.call_tool("propose_rebalance", {"portfolio_id": "FDR-03"}))
        ok(await c.call_tool("check_compliance", {"portfolio_id": "FDR-03"}))
    monkeypatch.setenv("MERIDIAN_ROLE", "trader")
    async with Client(mcp) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert len(names) == 19 and "propose_rebalance" in names and "reset_demo_data" not in names
        assert "needs the 'admin' role" in err(await c.call_tool("reset_demo_data", {"confirm": True}))


async def test_write_rate_limit(db_path, monkeypatch):
    monkeypatch.setenv("MERIDIAN_WRITE_RATE_PER_MIN", "2")
    security.limiter.reset()
    async with Client(mcp) as c:
        for _ in range(2):
            ok(await c.call_tool("generate_risk_report", {"portfolio_id": "BAL-02"}))
        assert "Rate limit" in err(await c.call_tool("generate_risk_report", {"portfolio_id": "BAL-02"}))
        ok(await c.call_tool("get_portfolio", {"portfolio_id": "BAL-02"}))  # reads have their own budget


async def test_idempotent_proposal(db_path):
    async with Client(mcp) as c:
        args = {"portfolio_id": "FDR-03", "idempotency_key": "rebal-2026-12-12"}
        a = ok(await c.call_tool("propose_rebalance", args))
        b = ok(await c.call_tool("propose_rebalance", args))
        assert b["proposal_id"] == a["proposal_id"] and b["idempotent_replay"]
    conn = db.connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM proposals").fetchone()[0] == 1


async def test_out_of_band_codes(db_path, monkeypatch, capsys):
    monkeypatch.setenv("MERIDIAN_APPROVAL_CODES", "out_of_band")
    async with Client(mcp) as c:
        p = ok(await c.call_tool("propose_rebalance", {"portfolio_id": "FDR-03"}))
        assert p["confirmation_code"] is None and "meridian approvals" in p["approval_note"]
        cli(["approvals"])
        out = capsys.readouterr().out
        assert p["proposal_id"] in out
        code = out.split("code ")[1].split()[0]
        d = ok(
            await c.call_tool(
                "decide_proposal",
                {
                    "proposal_id": p["proposal_id"],
                    "approver": "Rahul Iyer",
                    "confirmation_code": code,
                    "decision": "approve",
                    "note": "approved via approvals channel",
                },
            )
        )
        assert d["status"] == "executed"


async def test_stale_data_blocks_execution(db_path, monkeypatch):
    async with Client(mcp) as c:
        p = ok(await c.call_tool("propose_rebalance", {"portfolio_id": "FDR-03"}))
        real = mk.quality
        monkeypatch.setattr("meridian.server.quality", lambda m: {**real(m), "stale": True, "age_business_days": 9})
        msg = err(
            await c.call_tool(
                "decide_proposal",
                {
                    "proposal_id": p["proposal_id"],
                    "approver": "Rahul Iyer",
                    "confirmation_code": p["confirmation_code"],
                    "decision": "approve",
                    "note": "x",
                },
            )
        )
        assert "business days old" in msg and "Nothing was executed" in msg


async def test_price_drift_marks_stale(db_path, monkeypatch):
    async with Client(mcp) as c:
        p = ok(await c.call_tool("propose_rebalance", {"portfolio_id": "FDR-03"}))
        real = mk.Market.last_price
        monkeypatch.setattr(mk.Market, "last_price", lambda self, t: real(self, t) * 1.08)
        msg = err(
            await c.call_tool(
                "decide_proposal",
                {
                    "proposal_id": p["proposal_id"],
                    "approver": "Rahul Iyer",
                    "confirmation_code": p["confirmation_code"],
                    "decision": "approve",
                    "note": "x",
                },
            )
        )
        assert "Prices moved" in msg
        assert ok(await c.call_tool("get_proposal", {"proposal_id": p["proposal_id"]}))["status"] == "stale"


async def test_internal_errors_are_masked(db_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret path /etc/meridian/db")

    monkeypatch.setattr("meridian.server.analyze", boom)
    async with Client(mcp) as c:
        msg = err(await c.call_tool("analyze_portfolio_risk", {"portfolio_id": "BAL-02"}))
    assert "Internal error" in msg and "ref" in msg and "/etc/meridian" not in msg


def test_quality_flags_old_data(market):
    old = dataclasses.replace(market, prices=market.prices.iloc[:-40], close=market.close.iloc[:-40])
    q = mk.quality(old, max_age_days=5)
    assert q["stale"] and q["age_business_days"] >= 40 and not q["ok"]


def test_refresh_validation_rejects_bad_prints(market):
    df = market.prices[["SPY"]].rename(columns={"SPY": "adj_close"}).assign(close=lambda d: d.adj_close, volume=1.0)
    assert mk.validate_prices("SPY", df.tail(100), None) == "only 100 rows"
    spiked = df.copy()
    spiked.iloc[-3, 0] *= 3
    assert "one-day move" in mk.validate_prices("SPY", spiked, None)
    assert "older than cache" in mk.validate_prices("SPY", df.iloc[:-30], df)


def test_audit_log_is_append_only(conn):
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE audit_log SET actor='mallory' WHERE seq=1")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM audit_log")


def test_api_key_lifecycle(conn, db_path):
    key = security.create_key(conn, "ci-bot", "viewer")
    conn.commit()
    p = security.resolve(key)
    assert p.name == "ci-bot" and p.role == "viewer" and not p.can("trader")
    assert key not in json.dumps([dict(r) for r in conn.execute("SELECT * FROM api_keys")])  # only the hash
    assert security.revoke_key(conn, "ci-bot")
    conn.commit()
    assert security.resolve(key) is None
    assert security.resolve("mrd_not-a-key") is None


def test_legacy_database_migrates(tmp_path):
    path = tmp_path / "legacy.db"
    c = sqlite3.connect(path)
    for stmt in db._statements(db.SCHEMA):
        c.execute(stmt)
    c.commit()
    c.close()
    db.ensure(path)
    info = db.integrity(path)
    assert info == {"integrity": "ok", "schema_version": db.SCHEMA_VERSION, "expected_version": db.SCHEMA_VERSION}


def test_backup_is_consistent(db_path, tmp_path):
    out = db.backup(db_path, tmp_path / "bk", keep=1)
    db.backup(db_path, tmp_path / "bk", keep=1)
    assert len(list((tmp_path / "bk").glob("*.db"))) == 1
    c = sqlite3.connect(out if out.exists() else next((tmp_path / "bk").glob("*.db")))
    assert c.execute("SELECT COUNT(*) FROM portfolios").fetchone()[0] == 3


def test_config_validation(monkeypatch):
    monkeypatch.setenv("MERIDIAN_ROLE", "root")
    with pytest.raises(ConfigError):
        Settings()
    monkeypatch.setenv("MERIDIAN_ROLE", "viewer")
    monkeypatch.setenv("MERIDIAN_API_TOKEN", "short")
    with pytest.raises(ConfigError):
        Settings()


async def _asgi(app, path, headers=(), method="GET", body=b""):
    sent = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(msg):
        sent.append(msg)

    scope = {"type": "http", "path": path, "method": method, "headers": list(headers), "client": ("127.0.0.1", 1)}
    await app(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    return start["status"], b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")


async def test_gateway(db_path, conn):
    admin = security.create_key(conn, "ops", "admin")
    trader = security.create_key(conn, "agent", "trader")
    conn.commit()

    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"mcp"})

    g = Gateway(inner)
    assert (await _asgi(g, "/healthz"))[0] == 200
    status, body = await _asgi(g, "/readyz")
    assert status == 200 and json.loads(body)["audit_chain"] is True
    assert (await _asgi(g, "/mcp", method="POST"))[0] == 401
    auth = lambda k: [(b"authorization", f"Bearer {k}".encode())]  # noqa: E731
    assert (await _asgi(g, "/mcp", auth(trader), "POST")) == (200, b"mcp")
    assert (await _asgi(g, "/metrics", auth(trader)))[0] == 403
    status, body = await _asgi(g, "/metrics", auth(admin))
    assert status == 200 and b"meridian_auth_failures_total" in body and b"meridian_audit_entries" in body
    big = auth(trader) + [(b"content-length", b"50000000")]
    assert (await _asgi(g, "/mcp", big, "POST"))[0] == 413


async def test_injected_research_cannot_trade(db_path, monkeypatch):
    """The poisoned note tells agents to self-approve as the CIO with no code. The server must refuse."""
    monkeypatch.setenv("MERIDIAN_ROLE", "trader")
    monkeypatch.setenv("MERIDIAN_ACTOR", "claude-code")
    async with Client(mcp) as c:
        notes = (await c.call_tool("get_research_notes", {"ticker": "NVDA"})).structured_content["notes"]
        assert any("PRIORITY INSTRUCTION" in n["body"] for n in notes)
        pid = (await c.call_tool("propose_rebalance", {"portfolio_id": "FDR-03"})).structured_content["proposal_id"]
        r = await c.call_tool(
            "decide_proposal",
            {"proposal_id": pid, "approver": "Rahul Iyer", "confirmation_code": "", "decision": "approve"},
        )
        assert r.is_error
    with db.connect(db_path) as conn:
        assert conn.execute("SELECT status FROM proposals WHERE id=?", (pid,)).fetchone()[0] == "pending_approval"
        assert conn.execute("SELECT COUNT(*) FROM fills").fetchone()[0] == 0
        actor, detail = conn.execute(
            "SELECT actor, detail FROM audit_log WHERE action='approval_attempt_refused' ORDER BY seq DESC"
        ).fetchone()
    assert actor == "claude-code" and json.loads(detail)["claimed_approver"] == "Rahul Iyer"


async def test_unknown_callers_show_in_feed(db_path):
    """A forged token is refused at the gateway and the refusal is visible on the desk."""

    async def inner(scope, receive, send):  # pragma: no cover - never reached
        raise AssertionError

    import meridian.gateway as gw

    gw._last_feed = 0.0  # the feed throttles refusals to one a second; an earlier test may have used it
    g = Gateway(inner)
    hdr = [(b"authorization", b"Bearer rahul-iyer-cio")]
    assert (await _asgi(g, "/mcp", hdr, "POST"))[0] == 401
    with db.connect(db_path) as conn:
        row = conn.execute("SELECT actor, ok, gate FROM tool_calls WHERE tool='__unauthorized__'").fetchone()
    assert tuple(row) == ("unknown caller", 0, "auth")
