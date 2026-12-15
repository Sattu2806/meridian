"""The dashboard as the human desk: approvals, what-if shocks and the trading halt."""

import pytest
from mcp import Client
from starlette.testclient import TestClient

from meridian import dashboard, db
from meridian.config import settings
from meridian.server import mcp

H = {"x-meridian-desk": "1"}
pytestmark = pytest.mark.anyio


@pytest.fixture
def ui(db_path):
    return TestClient(dashboard.app(), base_url="http://127.0.0.1:8767")


async def _propose() -> str:
    async with Client(mcp) as c:
        r = await c.call_tool("propose_rebalance", {"portfolio_id": "FDR-03"})
    return r.structured_content["proposal_id"]


async def test_desk_approves_through_mcp(ui):
    pid = await _propose()
    pending = ui.get("/api/state").json()["pending"]
    assert pending[0]["id"] == pid and pending[0]["orders"]
    r = ui.post("/api/decide", json={"proposal_id": pid, "approver": "Elena Marsh"}, headers=H).json()
    assert not r["ok"] and "5,000,000" in r["error"]
    r = ui.post("/api/decide", json={"proposal_id": pid, "approver": "Rahul Iyer"}, headers=H).json()
    assert r["ok"] and r["result"]["status"] == "executed"
    with db.connect(settings().db_path) as conn:
        actors = {r[0] for r in conn.execute("SELECT actor FROM tool_calls WHERE tool='decide_proposal'")}
    assert "desk" in actors


async def test_halt_blocks_agents_but_not_analysis(ui):
    assert ui.post("/api/halt", json={"halted": True, "reason": "test"}, headers=H).json()["halted"]
    assert ui.get("/api/state").json()["halt"]["value"] == "test"
    async with Client(mcp) as c:
        r = await c.call_tool("propose_rebalance", {"portfolio_id": "FDR-03"})
        assert r.is_error and "halted" in r.content[0].text
        assert not (await c.call_tool("analyze_portfolio_risk", {"portfolio_id": "FDR-03"})).is_error
    ui.post("/api/halt", json={"halted": False}, headers=H)
    assert ui.get("/api/state").json()["halt"] is None
    with db.connect(settings().db_path) as conn:
        acts = [r[0] for r in conn.execute("SELECT action FROM audit_log ORDER BY seq")]
    assert "trading_halted" in acts and "trading_resumed" in acts


async def test_shock_runs_as_desk(ui):
    r = ui.post("/api/shock", json={"portfolio_id": "FDR-03", "driver": "QQQ", "pct": -30}, headers=H).json()
    assert r["ok"] and r["result"]["pnl_usd"] < 0


async def test_cross_site_requests_refused(ui):
    assert ui.post("/api/halt", json={"halted": True}).status_code == 403
    bad = {**H, "origin": "https://evil.example"}
    assert ui.post("/api/halt", json={"halted": True}, headers=bad).status_code == 403
    assert ui.get("/api/state").json()["halt"] is None


async def test_feed_shows_which_check_decided(ui, monkeypatch):
    """Every call lands in the activity feed with the caller's role and the check that decided it."""
    monkeypatch.setenv("MERIDIAN_ROLE", "viewer")
    monkeypatch.setenv("MERIDIAN_ACTOR", "compliance-agent")
    async with Client(mcp) as c:
        visible = len((await c.list_tools()).tools)
        assert (await c.call_tool("propose_rebalance", {"portfolio_id": "FDR-03"})).is_error
    monkeypatch.setenv("MERIDIAN_ROLE", "trader")
    monkeypatch.setenv("MERIDIAN_ACTOR", "claude-code")
    ui.post("/api/halt", json={"halted": True}, headers=H)
    async with Client(mcp) as c:
        assert (await c.call_tool("propose_rebalance", {"portfolio_id": "FDR-03"})).is_error
        assert not (await c.call_tool("check_compliance", {"portfolio_id": "FDR-03"})).is_error
    ui.post("/api/halt", json={"halted": False}, headers=H)
    calls = {(c["actor"], c["tool"], c["gate"]): c for c in ui.get("/api/state").json()["calls"]}
    assert ("compliance-agent", "propose_rebalance", "role") in calls
    assert ("claude-code", "propose_rebalance", "halt") in calls
    assert calls[("claude-code", "check_compliance", "ok")]["role"] == "trader"
    disc = calls[("compliance-agent", "__tools_list__", "ok")]["args"]
    assert disc["visible"] == visible < disc["total"]
