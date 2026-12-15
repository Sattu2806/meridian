"""Scripted walkthrough of Meridian over a real MCP stdio connection, built for screen recording.

uv run python scripts/demo.py            # runs straight through
uv run python scripts/demo.py --pause    # waits for Enter between scenes
uv run python scripts/demo.py --slow     # 1.5 s between tool calls, to film beside `meridian ui`

It resets and drives the shared desk database, so the live dashboard (`uv run meridian ui`) shows every call.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import Client, StdioServerParameters

from meridian.config import settings
from meridian.db import reset

ROOT = Path(__file__).resolve().parents[1]
DB = settings().db_path
SLOW = 0.0

B, D, R, G, Y, C, X = "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[33m", "\033[36m", "\033[0m"


def money(v: float) -> str:
    return f"${v / 1e6:.2f}M" if abs(v) >= 1e6 else f"${v / 1e3:.0f}k" if abs(v) >= 1e3 else f"${v:.0f}"


def bar(v: float, scale: float, width: int = 28) -> str:
    return "█" * max(0, round(width * abs(v) / scale))


class Demo:
    def __init__(self, client: Client, pause: bool, who: str = "claude-agent"):
        self.c, self.pause, self.n, self.who = client, pause, 0, who

    def scene(self, title: str, line: str = "") -> None:
        self.n += 1
        if self.pause and self.n > 1:
            input(f"{D}  [enter]{X}")
        print(f"\n{B}{C}━━ {self.n}. {title} {'━' * max(0, 70 - len(title))}{X}")
        if line:
            print(f"{D}{line}{X}")

    async def tool(self, name: str, args: dict | None = None) -> dict:
        await asyncio.sleep(SLOW)
        tag = "" if self.who == "claude-agent" else f"{C}[{self.who}]{X} "
        print(f"{tag}{Y}→ {name}({json.dumps(args or {}, separators=(', ', '='))[1:-1]}){X}")
        t = time.perf_counter()
        r = await self.c.call_tool(name, args or {})
        ms = (time.perf_counter() - t) * 1000
        if r.is_error:
            print(f"{R}✗ {r.content[0].text}{X}  {D}({ms:.0f} ms){X}")
            return {"_error": r.content[0].text}
        print(f"{D}  ✓ {ms:.0f} ms{X}")
        return r.structured_content or {}


async def run(pause: bool) -> None:
    reset(DB)
    env = {**os.environ, "MERIDIAN_DB": str(DB), "MERIDIAN_ACTOR": "claude-agent"}
    params = StdioServerParameters(command="uv", args=["run", "--quiet", "meridian"], env=env, cwd=str(ROOT))

    async def plug_in(who: str) -> tuple[Demo, AsyncExitStack]:
        """A second agent opens its own MCP session (its own server process) and shows up on the mesh."""
        stack = AsyncExitStack()
        p = StdioServerParameters(
            command="uv", args=["run", "--quiet", "meridian"], env={**env, "MERIDIAN_ACTOR": who}, cwd=str(ROOT)
        )
        cl = await stack.enter_async_context(Client(p))
        print(f"{G}⇄ {who} plugged in{X}")
        await asyncio.sleep(SLOW)
        return Demo(cl, False, who), stack

    async with Client(params) as client:
        d = Demo(client, pause)
        tools = (await client.list_tools()).tools
        print(f"{B}Meridian MCP{X} connected over stdio · {len(tools)} tools · real market data")

        d.scene("The desk", "Three client portfolios. Where do we stand this morning?")
        s = await d.tool("get_market_snapshot")
        spy = s["headline"]["SPY"]
        print(
            f"  Prices as of {B}{s['as_of']}{X} · SPY 1w {spy['1w_pct']:+.1f}%  1m {spy['1m_pct']:+.1f}%  "
            f"YTD {spy['ytd_pct']:+.1f}%"
        )
        ps = await d.tool("list_portfolios")
        for p in ps["portfolios"]:
            col = {"pass": G, "warn": Y, "fail": R}[p["compliance"]]
            print(
                f"   {p['id']:<10} {p['name']:<34} {money(p['nav_usd']):>8}  largest {p['largest_position']:<11} "
                f"{col}{p['compliance'].upper()}{X}"
            )

        d.scene("A founder's account: 46% in one stock", "Dana Whitfield joined early. The basis is tiny.")
        a = await d.tool("analyze_portfolio_risk", {"portfolio_id": "FDR-03"})
        print(
            f"  Volatility {B}{a['volatility_annual_pct']}%{X} · 1-day 99% VaR "
            f"{B}{money(a['var']['var99']['historical']['usd'])}{X} · ES99 {a['var']['es99']['pct']}%"
        )
        top = a["top_risk_contributors"]
        for r in top[:5]:
            print(
                f"   {r['ticker']:<6} weight {r['weight_pct']:>5.1f}%  risk {r['pct_of_risk']:>5.1f}%  "
                f"{R}{bar(r['pct_of_risk'], 100)}{X}"
            )

        d.scene("Replay real crises on today's holdings")
        st = await d.tool("stress_test_portfolio", {"portfolio_id": "FDR-03", "include_hypothetical": False})
        worst = max(abs(x["pnl_pct_nav"]) for x in st["historical"])
        for x in st["historical"]:
            col = R if x["pnl_usd"] < 0 else G
            print(
                f"   {x['name']:<34} {col}{x['pnl_pct_nav']:>+6.1f}% {bar(x['pnl_pct_nav'], worst, 22):<22}{X} "
                f"{D}SPY {x['benchmark_return_pct']:+.1f}%{X}"
            )

        d.scene("The catch: selling costs tax", "How much risk does each tax dollar buy off?")
        f = await d.tool(
            "tax_vs_risk_frontier", {"portfolio_id": "FDR-03", "tax_budgets_usd": [0, 100000, 250000, 500000, 1000000]}
        )
        print(f"  Embedded tax if sold today: {B}{money(f['embedded_tax_usd'])}{X}")
        for r in f["frontier"]:
            print(
                f"   tax budget {money(r['tax_budget'] or 0):>7} → vol {r['volatility_pct']:>5.1f}%  "
                f"largest {r['largest_position']:<11} {C}{bar(r['volatility_pct'], 32, 30)}{X}"
            )

        d.scene("Optimise: lot-level, tax-aware, mandate-aware", "Convex program over every tax lot (CVXPY + Clarabel)")
        p = await d.tool(
            "propose_rebalance", {"portfolio_id": "FDR-03", "objective": "min_risk", "tax_budget_usd": 250000}
        )
        print(f"  {p['summary']}")
        for o in p["orders"]:
            print(
                f"   {o['side']:<4} {o['shares']:>9,.0f} {o['ticker']:<6} ≈ {money(o['notional']):>8}"
                + (f"  {D}from {o['lots_sold']} lot(s), tax {money(o['est_tax'])}{X}" if o["side"] == "SELL" else "")
            )
        print(
            f"  Status {B}{p['status']}{X} · needs {B}{p['required_role'].upper()}{X} · "
            f"code {B}{p['confirmation_code']}{X}"
        )

        d.scene("The growth fund is breaking its own rules", "A second agent, the compliance bot, plugs in")
        cb, cb_stack = await plug_in("compliance-bot")
        for pid in ("BAL-02", "FDR-03"):
            await cb.tool("check_compliance", {"portfolio_id": pid})
        c = await cb.tool("check_compliance", {"portfolio_id": "GROWTH-01"})
        for r in c["results"]:
            if r["status"] != "pass":
                print(f"   {R if r['status'] == 'fail' else Y}{r['status'].upper():<5}{X} {r['detail']}")
        g = await d.tool("propose_rebalance", {"portfolio_id": "GROWTH-01"})
        print(f"  {g['summary']}")

        d.scene("Governance: four eyes, authority limits, codes")
        args = {"proposal_id": g["proposal_id"], "confirmation_code": g["confirmation_code"], "decision": "approve"}
        await d.tool("decide_proposal", {**args, "approver": "claude-agent"})
        await d.tool("decide_proposal", {**args, "approver": "Elena Marsh", "note": "ok"})
        await d.tool("decide_proposal", {**args, "approver": "Rahul Iyer"})
        res = await d.tool(
            "decide_proposal", {**args, "approver": "Rahul Iyer", "note": "GS frozen under MNPI wall, acknowledged"}
        )
        print(
            f"  {G}✓ executed on PAPER venue:{X} {len(res['fills'])} fills, implementation shortfall "
            f"{money(res['implementation_shortfall_usd'])}"
        )
        c = await cb.tool("check_compliance", {"portfolio_id": "GROWTH-01"})
        await cb_stack.aclose()
        print(f"{R}⇄ compliance-bot unplugged{X}")
        print(
            f"  Compliance now: {Y if c['status'] == 'warn' else G}{c['status'].upper()}{X} "
            f"{D}(only the frozen GS position remains){X}"
        )

        d.scene("Research: do smarter weights beat the index?", "Walk-forward, monthly, 10 bp costs, since 2016")
        qa, qa_stack = await plug_in("quant-agent")
        await qa.tool("compare_securities", {"tickers": ["SPY", "QQQ", "TLT", "GLD"]})
        bt = await qa.tool(
            "backtest_strategies", {"strategies": ["equal_weight", "risk_parity", "min_variance", "sixty_forty", "spy"]}
        )
        for r in bt["comparison"]:
            print(
                f"   {r['strategy']:<13} CAGR {r['cagr_pct']:>6.2f}%  vol {r['volatility_pct']:>5.1f}%  "
                f"Sharpe {r['sharpe']:>5.2f}  maxDD {r['max_drawdown_pct']:>6.1f}%"
            )
        print(f"{D}  {bt['caveats'][0]}{X}")
        await qa_stack.aclose()
        print(f"{R}⇄ quant-agent unplugged{X}")

        d.scene("Report and audit")
        rep = await d.tool("generate_risk_report", {"portfolio_id": "FDR-03"})
        print(f"  {G}{rep['path']}{X}")
        au = await d.tool("verify_audit_trail", {"last_n": 6})
        print(f"  {G if au['valid'] else R}{au['message']}{X}")
        for e in au["latest"]:
            print(f"{D}   #{e['seq']:<3} {e['actor']:<14} {e['action']:<26} {e['target']:<18} {e['hash']}{X}")
        print(f"\n{D}Fictional portfolios · real market data · paper trading only · not investment advice{X}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause", action="store_true")
    ap.add_argument("--slow", action="store_true")
    a = ap.parse_args()
    global SLOW
    SLOW = 1.5 if a.slow else 0.0
    try:
        asyncio.run(run(a.pause))
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
