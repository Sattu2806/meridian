"""End-to-end through a real MCP client session."""

import pathlib

import pytest
from mcp import Client

from meridian.server import mcp

pytestmark = pytest.mark.anyio


def ok(r):
    assert not r.is_error, r.content[0].text
    return r.structured_content


async def test_catalogue(db_path):
    async with Client(mcp) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        assert len(tools) == 21
        assert tools["decide_proposal"].annotations.destructive_hint
        assert tools["refresh_market_data"].annotations.open_world_hint
        assert tools["analyze_portfolio_risk"].annotations.read_only_hint
        res = await c.read_resource("meridian://portfolios/FDR-03")
        assert "NVDA" in res.contents[0].text
        assert len((await c.list_prompts()).prompts) == 3


async def test_rebalance_approval_and_execution(db_path):
    async with Client(mcp) as c:
        p = ok(await c.call_tool("propose_rebalance", {"portfolio_id": "GROWTH-01"}))
        pid, code = p["proposal_id"], p["confirmation_code"]
        assert p["status"] == "pending_approval" and p["required_role"] == "cio"
        assert p["analytics"]["after"]["compliance"] == "warn"  # only the frozen GS position remains

        r = await c.call_tool(
            "decide_proposal",
            {"proposal_id": pid, "approver": "meridian-agent", "confirmation_code": code, "decision": "approve"},
        )
        assert r.is_error and "not a registered approver" in r.content[0].text
        r = await c.call_tool(
            "decide_proposal",
            {
                "proposal_id": pid,
                "approver": "Elena Marsh",
                "confirmation_code": code,
                "decision": "approve",
                "note": "ok",
            },
        )
        assert r.is_error and "needs the CIO" in r.content[0].text
        r = await c.call_tool(
            "decide_proposal",
            {
                "proposal_id": pid,
                "approver": "Grace Liu",
                "confirmation_code": code,
                "decision": "approve",
                "note": "ok",
            },
        )
        assert r.is_error and "cannot approve trades" in r.content[0].text
        r = await c.call_tool(
            "decide_proposal",
            {"proposal_id": pid, "approver": "Rahul Iyer", "confirmation_code": code, "decision": "approve"},
        )
        assert r.is_error and "note" in r.content[0].text  # warnings need acknowledgement
        d = ok(
            await c.call_tool(
                "decide_proposal",
                {
                    "proposal_id": pid,
                    "approver": "Rahul Iyer",
                    "confirmation_code": code,
                    "decision": "approve",
                    "note": "GS frozen under MNPI wall, acknowledged",
                },
            )
        )
        assert d["status"] == "executed" and d["fills"]

        comp = ok(await c.call_tool("check_compliance", {"portfolio_id": "GROWTH-01"}))
        assert comp["status"] == "warn"
        audit = ok(await c.call_tool("verify_audit_trail", {"last_n": 100}))
        assert audit["valid"]
        assert {"approval_denied_authority", "rebalance_executed", "order_filled"} <= {
            e["action"] for e in audit["latest"]
        }


async def test_stale_after_holdings_change(db_path):
    async with Client(mcp) as c:
        a = ok(
            await c.call_tool(
                "propose_rebalance", {"portfolio_id": "FDR-03", "objective": "min_risk", "tax_budget_usd": 100000}
            )
        )
        b = ok(
            await c.call_tool(
                "propose_rebalance", {"portfolio_id": "FDR-03", "objective": "min_risk", "tax_budget_usd": 200000}
            )
        )
        ok(
            await c.call_tool(
                "decide_proposal",
                {
                    "proposal_id": b["proposal_id"],
                    "approver": "Elena Marsh",
                    "confirmation_code": b["confirmation_code"],
                    "decision": "approve",
                    "note": "glide path step 1",
                },
            )
        )
        r = await c.call_tool(
            "decide_proposal",
            {
                "proposal_id": a["proposal_id"],
                "approver": "Elena Marsh",
                "confirmation_code": a["confirmation_code"],
                "decision": "approve",
                "note": "x",
            },
        )
        assert r.is_error and "Holdings changed" in r.content[0].text
        blot = ok(await c.call_tool("get_trade_blotter", {"portfolio_id": "FDR-03"}))
        assert blot["realized_gains_usd"]["long_term"] > 0


async def test_reports_and_research(db_path):
    async with Client(mcp) as c:
        rep = ok(await c.call_tool("generate_risk_report", {"portfolio_id": "FDR-03"}))
        assert "DeepSeek" in pathlib.Path(rep["path"]).read_text()
        bt = ok(await c.call_tool("backtest_strategies", {"strategies": ["spy", "sixty_forty"], "start": "2018-01-01"}))
        assert len(bt["comparison"]) == 2
        st = ok(await c.call_tool("stress_test_portfolio", {"portfolio_id": "BAL-02"}))
        assert len(st["historical"]) == 8 and len(st["hypothetical"]) == 5


async def test_guards(db_path):
    async with Client(mcp) as c:
        r = await c.call_tool("get_security", {"ticker": "DOGE"})
        assert r.is_error and "universe" in r.content[0].text
        r = await c.call_tool("run_custom_shock", {"portfolio_id": "BAL-02", "shocks": {"BTC": -50}})
        assert r.is_error
        r = await c.call_tool("get_portfolio", {"portfolio_id": "NOPE"})
        assert r.is_error and "Unknown portfolio" in r.content[0].text
        r = await c.call_tool("reset_demo_data", {})
        assert r.is_error
