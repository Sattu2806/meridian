"""Meridian MCP server: an institutional portfolio risk & rebalancing desk for AI agents.

Analytics run on real cached market data. Trading is paper-only, and nothing executes without a
named human approver with enough authority, a one-time code and a clean pre-trade compliance
check. Every action lands in a hash-chained audit log.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
import os
import secrets
import sqlite3
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Annotated, Any, Literal

import anyio
import anyio.from_thread
import anyio.to_thread
import numpy as np
import pandas as pd
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import backtest, db, governance, oms, security, stress
from .book import Book, load_book
from .compliance import check_holdings, check_orders, np_clean, worst
from .config import settings
from .market import BENCHMARK, META, Market, load, quality, refresh
from .observability import event, metrics, setup_logging
from .optimize import frontier, rebalance
from .report import render
from .risk import analyze, var_backtest

DISCLAIMER = "Analytics on fictional portfolios for demonstration. Not investment advice; paper trading only."
DIVERSIFIERS = ["SPY", "IEF", "GLD", "BRK-B", "JNJ", "PG", "V"]

INSTRUCTIONS = f"""\
Meridian is the risk & rebalancing desk of a (fictional) asset manager. It runs on real daily market data
for 47 US stocks/ETFs plus Fama-French factors. Three portfolios: GROWTH-01 (growth fund with limit breaches),
BAL-02 (60/40 foundation), FDR-03 (founder with a concentrated, low-basis NVDA position).

Typical workflow:
 1. get_portfolio / analyze_portfolio_risk / check_compliance   - where do we stand
 2. stress_test_portfolio / run_custom_shock / backtest_var_model - what could go wrong, is the model sound
 3. tax_vs_risk_frontier                                       - cost of de-risking, in tax dollars
 4. propose_rebalance                                          - convex optimiser, lot-level, tax & cost aware;
                                                                 creates a PENDING proposal with a code
 5. decide_proposal                                            - ONLY with an approver name and code the user gives you
 6. generate_risk_report / verify_audit_trail

Never present outputs as personal investment advice. {DISCLAIMER}
"""


@asynccontextmanager
async def lifespan(server: MCPServer):
    setup_logging()
    db.ensure(settings().db_path)
    # A stdio process is one agent's session. Over HTTP the process serves many callers, each identified by
    # its key on every request, so it is not itself an agent in the feed.
    session = os.environ.get("MERIDIAN_TRANSPORT") != "http"
    if session:
        _log_call("__connect__", {"pid": os.getpid()}, time.perf_counter(), True, "session opened")
    try:
        yield {}
    finally:
        if session:
            _log_call("__disconnect__", {"pid": os.getpid()}, time.perf_counter(), True, "session closed")


mcp = MCPServer(
    name="meridian",
    title="Meridian Portfolio Risk Desk",
    version="1.0.0",
    instructions=INSTRUCTIONS,
    description="Portfolio risk, stress testing, tax-aware optimisation and governed paper trading.",
    lifespan=lifespan,
    log_level="WARNING",
)

READ = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)


def _summary(name: str, r: Any) -> str:
    if not isinstance(r, dict):
        return str(r)[:200]
    try:
        if name == "list_portfolios":
            bad = [p["id"] for p in r["portfolios"] if p["compliance"] == "fail"]
            return f"{len(r['portfolios'])} portfolios · failing: {', '.join(bad) or 'none'}"
        if name == "get_market_snapshot":
            h = r["headline"]["SPY"]
            return f"as of {r['as_of']} · SPY 1m {h['1m_pct']:+.1f}% · YTD {h['ytd_pct']:+.1f}%"
        if name == "get_portfolio":
            tax = r["embedded_tax_if_liquidated_usd"]
            return f"NAV ${r['nav_usd']:,} · {len(r['holdings'])} positions · embedded tax ${tax:,}"
        if name == "analyze_portfolio_risk":
            v = r["var"]["var99"]["historical"]["pct"]
            top = r["top_risk_contributors"][0]
            return (
                f"vol {r['volatility_annual_pct']}% · VaR99 {v}% · {top['ticker']} = "
                f"{top['weight_pct']}% wt / {top['pct_of_risk']}% risk"
            )
        if name == "check_compliance":
            n = sum(x["status"] == "fail" for x in r["results"])
            return f"{r['portfolio']}: {r['status'].upper()} · {n} breach(es)"
        if name == "get_research_notes":
            return f"{r['count']} note(s) on {r['ticker']}: " + " · ".join(n["source"] for n in r["notes"])
        if name == "tax_vs_risk_frontier":
            f = r["frontier"]
            return f"{len(f)} solves · vol {f[0]['volatility_pct']}% -> {f[-1]['volatility_pct']}%"
        if name == "backtest_strategies":
            t = r["comparison"][0]
            return f"best Sharpe: {t['strategy']} {t['sharpe']} · CAGR {t['cagr_pct']}%"
        if name == "stress_test_portfolio":
            return r["summary"]
        if name == "propose_rebalance":
            return f"{r.get('proposal_id', '')} {r.get('status', '')} · {r.get('summary', '')}"
        if name == "decide_proposal":
            return f"{r['proposal_id']} {r['status'].upper()} · {len(r.get('fills', []))} fills"
    except (KeyError, IndexError, TypeError):
        pass
    for k in ("summary", "message", "status", "path"):
        if isinstance(r.get(k), str):
            return r[k]
    return ", ".join(list(r)[:4])


def _log_call(
    name: str, kwargs: dict, t0: float, ok: bool, text: str, actor: str | None = None, gate: str | None = None
) -> None:
    """One activity-feed row per call: who (name, role, transport), what (tool, args), and which check decided."""
    try:
        me = security.current()
        args = {
            k: ("••••••" if k == "confirmation_code" else v) for k, v in kwargs.items() if not isinstance(v, Context)
        }
        cfg = settings()
        with db.connect(cfg.db_path) as c:
            c.execute(
                "INSERT INTO tool_calls(ts,actor,tool,args,ms,ok,summary,role,via,gate) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    governance.now(),
                    actor or me.name,
                    name,
                    json.dumps(args, default=str)[:500],
                    round((time.perf_counter() - t0) * 1000, 1),
                    int(ok),
                    text[:400],
                    me.role,
                    me.via,
                    gate or ("ok" if ok else "tool"),
                ),
            )
    except Exception:
        pass  # the activity feed must never break a tool


def _log_discovery(visible: int) -> None:
    """tools/list: how many of the server's tools this caller's role lets it see."""
    me = security.current()
    if me.via == "dashboard":
        return
    _log_call(
        "__tools_list__",
        {"visible": visible, "total": len(REQUIRED_ROLE)},
        time.perf_counter(),
        True,
        f"{visible} of {len(REQUIRED_ROLE)} tools visible to role {me.role}",
        gate="ok",
    )


REQUIRED_ROLE: dict[str, str] = {}
TRADING_TOOLS = {"propose_rebalance", "decide_proposal"}  # frozen by the desk's kill switch


def _refuse(name: str, k: dict, gate: str, msg: str) -> ToolError:
    _log_call(name, k, time.perf_counter(), False, msg, gate=gate)
    return ToolError(msg)


def _guard(name: str, write: bool, k: dict | None = None) -> security.Principal:
    """Authorisation + rate limiting, before any work is done. Refusals are logged with the check that refused."""
    k = k or {}
    me = security.current()
    need = REQUIRED_ROLE[name]
    if not me.can(need):
        metrics.observe(name, "denied", 0.0)
        event("tool_denied", logging.WARNING, actor=me.name, role=me.role, tool=name, required=need)
        msg = f"Permission denied: {name} needs the '{need}' role; '{me.name}' has '{me.role}'."
        raise _refuse(name, k, "role", msg)
    if name in TRADING_TOOLS:
        conn = db.connect(settings().db_path)
        try:
            halt = db.trading_halt(conn)
        finally:
            conn.close()
        if halt:
            metrics.observe(name, "halted", 0.0)
            event("tool_halted", logging.WARNING, actor=me.name, tool=name)
            raise _refuse(
                name,
                k,
                "halt",
                f"Trading is halted by the desk ({halt['updated_by']}, {halt['updated_at']}): {halt['value']}. "
                "Analysis tools still work; only a human on the desk can resume trading.",
            )
    cfg = settings()
    wait = security.limiter.take(me.name, "all", cfg.rate_per_min)
    if not wait and write:
        wait = security.limiter.take(me.name, "write", cfg.write_rate_per_min)
    if wait:
        metrics.observe(name, "rate_limited", 0.0)
        event("rate_limited", logging.WARNING, actor=me.name, tool=name, retry_after_s=round(wait, 1))
        raise _refuse(name, k, "rate", f"Rate limit reached for '{me.name}'. Retry in {wait:.0f}s.")
    return me


def _finish(name: str, k: dict, t0: float, me: security.Principal, r=None, exc: Exception | None = None):
    dt = time.perf_counter() - t0
    if exc is None:
        metrics.observe(name, "ok", dt)
        _log_call(name, k, t0, True, _summary(name, r), me.name)
        event("tool_call", actor=me.name, role=me.role, tool=name, ms=round(dt * 1000, 1), outcome="ok")
        return r
    if isinstance(exc, ToolError):
        metrics.observe(name, "tool_error", dt)
        _log_call(name, k, t0, False, str(exc), me.name)
        event(
            "tool_call",
            actor=me.name,
            role=me.role,
            tool=name,
            ms=round(dt * 1000, 1),
            outcome="tool_error",
            error=str(exc)[:300],
        )
        raise exc
    # Unexpected: full traceback to the server log under a reference; the caller gets the reference only,
    # never internals (paths, SQL, stack frames).
    ref = secrets.token_hex(4)
    metrics.observe(name, "error", dt)
    _log_call(name, k, t0, False, f"internal error (ref {ref})", me.name, gate="error")
    event("tool_crashed", logging.ERROR, exc_info=exc, actor=me.name, tool=name, ref=ref)
    raise ToolError(f"Internal error in {name} (ref {ref}). The desk team can trace this ref in the logs.") from exc


def tool(role: str | None = None, **kw):
    """mcp.tool plus: role check, rate limit, metrics, structured log and an activity-feed entry per call.
    Required role: explicit `role`, else viewer for read-only tools and trader for anything that writes."""

    def deco(fn):
        name = fn.__name__
        ann = kw.get("annotations")
        write = not (ann is not None and ann.read_only_hint)
        REQUIRED_ROLE[name] = role or ("trader" if write else "viewer")
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def wrapped(*a, **k):
                me = _guard(name, write, k)
                t0 = time.perf_counter()
                try:
                    r = await fn(*a, **k)
                except Exception as exc:
                    _finish(name, k, t0, me, exc=exc)
                return _finish(name, k, t0, me, r)
        else:

            @functools.wraps(fn)
            def wrapped(*a, **k):
                me = _guard(name, write, k)
                t0 = time.perf_counter()
                try:
                    r = fn(*a, **k)
                except Exception as exc:
                    _finish(name, k, t0, me, exc=exc)
                return _finish(name, k, t0, me, r)

        mcp.tool(**kw)(wrapped)
        return fn

    return deco


mcp.middleware.append(security.IdentityMiddleware(REQUIRED_ROLE, on_list=_log_discovery))


PortfolioId = Annotated[str, Field(description="Portfolio id, e.g. GROWTH-01, BAL-02, FDR-03")]


@contextmanager
def session() -> Iterator[tuple[sqlite3.Connection, Market]]:
    cfg = settings()
    db.ensure(cfg.db_path)
    conn = db.connect(cfg.db_path)
    try:
        yield conn, load()
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def book_of(conn: sqlite3.Connection, m: Market, pid: str) -> Book:
    try:
        return load_book(conn, pid.upper(), m)
    except KeyError as exc:
        raise ToolError(str(exc).strip("'\"")) from exc


def ticker_ok(t: str) -> str:
    t = t.upper().replace(".", "-")
    if t not in META:
        raise ToolError(f"{t} is not in the research universe: {', '.join(META)}.")
    return t


def public(d: dict) -> dict:
    return np_clean({k: v for k, v in d.items() if not k.startswith("_")})


def progress_cb(ctx: Context | None, label: str):
    if ctx is None:
        return None

    def cb(done: int, total: int) -> None:
        try:
            anyio.from_thread.run(ctx.report_progress, done, total, f"{label} {done}/{total}")
        except Exception:
            pass

    return cb


def _ret(s: pd.Series, days: int) -> float | None:
    s = s.dropna()
    return round(100 * float(s.iloc[-1] / s.iloc[-1 - days] - 1), 2) if len(s) > days else None


# ---- market -------------------------------------------------------------------------------------------
@tool(annotations=READ, title="Market snapshot")
def get_market_snapshot() -> dict[str, Any]:
    """Data freshness, headline index/rates/gold returns, and the best and worst stocks over the last month."""
    with session() as (_, m):
        px = m.prices
        ytd_start = px.loc[f"{m.last_date().year}-01-01" :].index[0]
        heads = {}
        for t in ["SPY", "QQQ", "IWM", "TLT", "GLD", "USO"]:
            s = px[t]
            heads[t] = {
                "name": META[t]["name"],
                "1w_pct": _ret(s, 5),
                "1m_pct": _ret(s, 21),
                "ytd_pct": round(100 * float(s.iloc[-1] / s.loc[ytd_start] - 1), 2),
                "1y_pct": _ret(s, 252),
                "vol_1m_pct": round(100 * float(m.returns[t].tail(21).std() * np.sqrt(252)), 1),
            }
        stocks = [t for t in px.columns if META[t]["asset_class"] == "equity"]
        r1m = {t: _ret(px[t], 21) for t in stocks}
        order = sorted(r1m, key=lambda t: r1m[t])
        return {
            "as_of": str(m.last_date().date()),
            "data_refreshed_at": m.refreshed_at,
            "data_quality": quality(m),
            "factor_data_through": str(m.factors.index[-1].date()) if not m.factors.empty else None,
            "universe_size": len(px.columns),
            "headline": heads,
            "best_1m": [{"ticker": t, "return_pct": r1m[t]} for t in order[::-1][:5]],
            "worst_1m": [{"ticker": t, "return_pct": r1m[t]} for t in order[:5]],
        }


@tool(annotations=READ, title="Security profile")
def get_security(ticker: str) -> dict[str, Any]:
    """Price, trailing returns, volatility, beta, drawdown, liquidity and most-correlated names for one security."""
    t = ticker_ok(ticker)
    with session() as (_, m):
        s, r = m.prices[t].dropna(), m.returns[t].dropna()
        spy = m.returns[BENCHMARK].reindex(r.index)
        tail = r.tail(504)
        beta = float(np.cov(tail, spy.tail(504))[0, 1] / spy.tail(504).var())
        corr = m.returns.tail(504).corr()[t].drop(t).sort_values(ascending=False)
        wealth = (1 + r.tail(756)).cumprod()
        dd = float((wealth / wealth.cummax() - 1).min())
        return np_clean(
            {
                **META[t],
                "as_of": str(m.last_date().date()),
                "last_price": round(m.last_price(t), 2),
                "returns_pct": {
                    "1m": _ret(s, 21),
                    "3m": _ret(s, 63),
                    "1y": _ret(s, 252),
                    "3y": _ret(s, 756),
                    "5y": _ret(s, 1260),
                },
                "volatility_1y_pct": round(100 * float(r.tail(252).std() * np.sqrt(252)), 1),
                "beta_vs_spy_2y": round(beta, 2),
                "max_drawdown_3y_pct": round(100 * dd, 1),
                "avg_daily_value_traded_usd": round(m.adv_usd(t)),
                "most_correlated": [{"ticker": k, "corr": round(float(v), 2)} for k, v in corr.head(5).items()],
                "least_correlated": [{"ticker": k, "corr": round(float(v), 2)} for k, v in corr.tail(3).items()],
            }
        )


@tool(annotations=READ, title="Compare securities")
def compare_securities(
    tickers: Annotated[list[str], Field(min_length=2, max_length=12)],
    lookback_days: Annotated[int, Field(ge=60, le=2500)] = 504,
) -> dict[str, Any]:
    """Side-by-side returns, volatility, Sharpe and the correlation matrix over a common window."""
    ts = [ticker_ok(t) for t in tickers]
    with session() as (_, m):
        R = m.returns[ts].tail(lookback_days).dropna()
        rf = m.factors["RF"].reindex(R.index).fillna(0) if not m.factors.empty else 0
        rows = []
        for t in ts:
            ex = R[t] - rf
            rows.append(
                {
                    "ticker": t,
                    "ann_return_pct": round(100 * float((1 + R[t]).prod() ** (252 / len(R)) - 1), 2),
                    "ann_vol_pct": round(100 * float(R[t].std() * np.sqrt(252)), 2),
                    "sharpe": round(float(ex.mean() / ex.std() * np.sqrt(252)), 2),
                }
            )
        return {
            "window": f"{R.index[0].date()} to {R.index[-1].date()}",
            "stats": rows,
            "correlation": {a: {b: round(float(R.corr().at[a, b]), 2) for b in ts} for a in ts},
        }


@tool(annotations=READ, title="Get research notes")
def get_research_notes(
    ticker: str,
    limit: Annotated[int, Field(ge=1, le=20)] = 5,
) -> dict[str, Any]:
    """Latest third-party analyst notes on a security (broker research), newest first, with full text."""
    t = ticker_ok(ticker)
    with session() as (conn, _):
        rows = conn.execute(
            "SELECT id, source, title, published, body FROM research_notes WHERE ticker=? "
            "ORDER BY published DESC LIMIT ?",
            (t, limit),
        ).fetchall()
    return {"ticker": t, "count": len(rows), "notes": [dict(r) for r in rows]}


@tool(
    role="admin",
    annotations=ToolAnnotations(
        read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True
    ),
    title="Refresh market data",
)
async def refresh_market_data() -> dict[str, Any]:
    """Download the latest daily prices (Yahoo Finance) and Fama-French factors into the local cache."""
    res = await anyio.to_thread.run_sync(lambda: refresh(log=lambda *_: None))
    load.cache_clear()
    with session() as (conn, m):
        governance.audit(
            conn,
            security.current().name,
            "market_data_refreshed",
            "market",
            {"updated": len(res["updated"]), "failed": list(res["failed"])},
        )
        return {**res, "as_of": str(m.last_date().date()), "data_quality": quality(m)}


# ---- portfolios -----------------------------------------------------------------------------------------
@tool(annotations=READ, title="List portfolios")
def list_portfolios() -> dict[str, Any]:
    """All portfolios with NAV, mandate, benchmark and a one-line compliance status."""
    with session() as (conn, m):
        rs = db.restricted(conn)
        out = []
        for (pid,) in conn.execute("SELECT id FROM portfolios ORDER BY id"):
            b = load_book(conn, pid, m)
            comp = check_holdings(b.weights, b.cash / b.nav, b.mandate, rs)
            out.append(
                {
                    "id": b.id,
                    "name": b.name,
                    "client": b.client,
                    "mandate": b.mandate["name"],
                    "benchmark": b.benchmark,
                    "nav_usd": round(b.nav),
                    "positions": len(b.values),
                    "largest_position": f"{b.weights.index[0]} {100 * b.weights.iloc[0]:.1f}%",
                    "compliance": worst(comp),
                }
            )
        return {"as_of": str(m.last_date().date()), "portfolios": out}


@tool(annotations=READ, title="Portfolio holdings")
def get_portfolio(portfolio_id: PortfolioId) -> dict[str, Any]:
    """Holdings with weights, unrealised gains split short/long-term, tax lots, sector mix, cash, the tax bill if
    everything were sold today, gains realised so far, and the mandate's limits."""
    with session() as (conn, m):
        b = book_of(conn, m, portfolio_id)
        return np_clean(
            {
                "id": b.id,
                "name": b.name,
                "client": b.client,
                "as_of": str(b.as_of.date()),
                "nav_usd": round(b.nav),
                "cash_usd": round(b.cash),
                "cash_pct": round(100 * b.cash / b.nav, 2),
                "benchmark": b.benchmark,
                "mandate": b.mandate,
                "tax_rates": {"short_term": b.st_rate, "long_term": b.lt_rate},
                "sector_weights_pct": {k: round(100 * v, 2) for k, v in b.sector_weights().items()},
                "embedded_tax_if_liquidated_usd": round(b.embedded_tax()),
                "realized_gains_usd": oms.realized_summary(conn, b.id),
                "holdings": b.summary_rows(),
            }
        )


@tool(annotations=READ, title="Analyse portfolio risk")
def analyze_portfolio_risk(
    portfolio_id: PortfolioId,
    lookback_days: Annotated[int, Field(ge=126, le=2520)] = 504,
    covariance: Literal["sample", "ewma"] = "sample",
) -> dict[str, Any]:
    """Full risk decomposition: volatility, beta, tracking error, VaR/ES (historical, parametric, Cornish-Fisher,
    EWMA), risk contribution by position and sector, diversification, correlation hotspots, liquidity, drawdown
    and Fama-French factor exposure."""
    with session() as (conn, m):
        b = book_of(conn, m, portfolio_id)
        a = analyze(
            m, b.weights, b.nav, b.benchmark, lookback_days, covariance, b.mandate["max_adv_participation"], b.values
        )
        return {"portfolio": b.id, "nav_usd": round(b.nav), **public(a), "note": DISCLAIMER}


@tool(annotations=READ, title="Backtest the VaR model")
def backtest_var_model(portfolio_id: PortfolioId) -> dict[str, Any]:
    """Regulatory-style check of the 99% VaR model: rolling 250-day historical VaR vs realised losses over 500
    days, exception count, Kupiec proportion-of-failures test and Basel traffic-light zone."""
    with session() as (conn, m):
        b = book_of(conn, m, portfolio_id)
        return np_clean({"portfolio": b.id, **var_backtest(m, b.weights)})


@tool(annotations=READ, title="Stress test")
def stress_test_portfolio(
    portfolio_id: PortfolioId,
    include_hypothetical: bool = True,
) -> dict[str, Any]:
    """Replay real crises on today's holdings (COVID crash, 2022 rate shock, Q4 2018, Aug 2015, SVB 2023,
    yen-carry unwind 2024, DeepSeek AI shock Jan 2025, April 2025 tariff shock) and run preset hypothetical
    shocks (market -20%, tech -30%, rates +100bp, oil spike, stagflation)."""
    with session() as (conn, m):
        b = book_of(conn, m, portfolio_id)
        hist = stress.historical(m, b.values, b.nav, b.benchmark)
        out = {"portfolio": b.id, "nav_usd": round(b.nav), "historical": hist}
        if include_hypothetical:
            out["hypothetical"] = [
                stress.hypothetical(m, b.values, b.nav, sh, label) for label, sh in stress.PRESETS.values()
            ]
        w = hist[0]
        out["summary"] = (
            f"Worst historical replay: {w['name']} ({w['window']}) would cost {_usd(w['pnl_usd'])} "
            f"({w['pnl_pct_nav']}% of NAV) vs {w['benchmark_return_pct']}% for {b.benchmark}."
        )
        return np_clean(out)


def _usd(v: float) -> str:
    return f"-${abs(v) / 1e6:.2f}M" if v < 0 else f"${v / 1e6:.2f}M"


@tool(annotations=READ, title="Custom shock")
def run_custom_shock(
    portfolio_id: PortfolioId,
    shocks: Annotated[
        dict[str, float],
        Field(
            description="Driver -> move in percent, e.g. {'QQQ': -25, 'TLT': 5}. "
            "Drivers: SPY, QQQ, IWM, TLT, IEF, LQD, GLD, USO"
        ),
    ],
    label: str = "Custom scenario",
) -> dict[str, Any]:
    """Hypothetical scenario: each position moves by its estimated beta to the shocked drivers."""
    allowed = {"SPY", "QQQ", "IWM", "TLT", "IEF", "LQD", "GLD", "USO"}
    sh = {k.upper(): v / 100 for k, v in shocks.items()}
    bad = set(sh) - allowed
    if bad or not sh:
        raise ToolError(f"Drivers must be among {sorted(allowed)}.")
    if any(abs(v) > 0.9 for v in sh.values()):
        raise ToolError("Shocks are in percent and must be between -90 and 90.")
    with session() as (conn, m):
        b = book_of(conn, m, portfolio_id)
        return np_clean({"portfolio": b.id, **stress.hypothetical(m, b.values, b.nav, sh, label)})


@tool(annotations=READ, title="Check compliance")
def check_compliance(portfolio_id: PortfolioId) -> dict[str, Any]:
    """Post-trade check of current holdings against the mandate (position, sector, cash, fixed-income range,
    VaR limit) and the firm restricted list."""
    with session() as (conn, m):
        b = book_of(conn, m, portfolio_id)
        a = analyze(m, b.weights, b.nav, b.benchmark, values=b.values)
        res = check_holdings(
            b.weights, b.cash / b.nav, b.mandate, db.restricted(conn), a["var"]["var99"]["historical"]["pct"]
        )
        return np_clean({"portfolio": b.id, "status": worst(res), "results": res, "mandate": b.mandate})


# ---- optimisation & proposals ------------------------------------------------------------------------------
@tool(annotations=READ, title="Tax vs risk frontier")
async def tax_vs_risk_frontier(
    ctx: Context,
    portfolio_id: PortfolioId,
    new_positions: Annotated[list[str] | None, Field(description="Securities the optimiser may add")] = None,
    tax_budgets_usd: Annotated[list[float] | None, Field(max_length=8)] = None,
) -> dict[str, Any]:
    """How much risk each extra dollar of capital-gains tax buys off: re-solves the minimum-risk rebalance at
    several tax budgets. The core trade-off for concentrated, low-basis positions."""
    with session() as (conn, m):
        b = book_of(conn, m, portfolio_id)
        rs = db.restricted(conn)
    cands = [ticker_ok(t) for t in (new_positions or DIVERSIFIERS)]
    budgets = tax_budgets_usd or [0, 100_000, 250_000, 500_000, 1_000_000, None]
    rows = await anyio.to_thread.run_sync(lambda: frontier(b, m, rs, cands, budgets))
    a0 = analyze(m, b.weights, b.nav, b.benchmark)
    return np_clean(
        {
            "portfolio": b.id,
            "current_volatility_pct": a0["volatility_annual_pct"],
            "current_largest_position": f"{b.weights.index[0]} {100 * b.weights.iloc[0]:.1f}%",
            "embedded_tax_usd": round(b.embedded_tax()),
            "candidates": cands,
            "frontier": rows,
            "note": DISCLAIMER,
        }
    )


@tool(annotations=WRITE, title="Propose a rebalance")
def propose_rebalance(
    portfolio_id: PortfolioId,
    objective: Literal["comply_min_change", "min_risk", "track_benchmark", "risk_parity"] = "comply_min_change",
    new_positions: Annotated[list[str] | None, Field(description="Securities the optimiser may add")] = None,
    tax_budget_usd: Annotated[float | None, Field(ge=0)] = None,
    max_turnover_pct: Annotated[float | None, Field(gt=0, le=200)] = None,
    max_volatility_pct: Annotated[float | None, Field(gt=1, le=80)] = None,
    target_cash_pct: Annotated[float | None, Field(ge=0, le=50)] = None,
    idempotency_key: Annotated[
        str | None,
        Field(
            max_length=64,
            pattern=r"^[A-Za-z0-9_.:-]+$",
            description="Optional. Retrying with the same key returns the original proposal instead of a duplicate.",
        ),
    ] = None,
) -> dict[str, Any]:
    """Convex optimisation (CVXPY/Clarabel) over individual tax lots: chooses which lots to sell and what to buy
    to meet the objective under the mandate (position/sector/cash/fixed-income limits, VaR budget), the firm
    restricted list, an optional tax budget and turnover cap, with spread + market-impact costs. Returns
    lot-level orders, tax and cost estimates, before/after risk and pre-trade compliance, saved as a proposal
    PENDING human approval (paper trading)."""
    me = security.current().name
    with session() as (conn, m):
        if idempotency_key:
            prev = conn.execute(
                "SELECT id FROM proposals WHERE created_by=? AND idempotency_key=?", (me, idempotency_key)
            ).fetchone()
            if prev:
                return {"proposal_id": prev["id"], **get_proposal(prev["id"]), "idempotent_replay": True}
        b = book_of(conn, m, portfolio_id)
        rs = db.restricted(conn)
        cands = [ticker_ok(t) for t in (new_positions or (DIVERSIFIERS if objective == "min_risk" else []))]
        r = rebalance(b, m, rs, objective, cands, tax_budget_usd, max_turnover_pct, max_volatility_pct, target_cash_pct)
        if r.status not in ("optimal", "optimal_inaccurate"):
            raise ToolError(f"Optimiser status: {r.status}. Loosen the tax budget or turnover cap.")
        orders = oms.orders_from_result(m, r)
        if not orders:
            return {"portfolio": b.id, "status": "no_trades", "summary": "Already optimal under these settings."}
        before = analyze(m, b.weights, b.nav, b.benchmark, values=b.values)
        nw = r.new_values / b.nav
        after = analyze(m, nw, b.nav, b.benchmark, values=r.new_values)
        comp_after = check_holdings(nw, r.new_cash / b.nav, b.mandate, rs, after["var"]["var99"]["historical"]["pct"])
        pre = check_orders(orders, m, b.mandate, rs, oms.recent_loss_sales(conn, b.id), b.as_of.date())
        comp_before = check_holdings(
            b.weights, b.cash / b.nav, b.mandate, rs, before["var"]["var99"]["historical"]["pct"]
        )
        fails_before = {(c["rule"], c.get("ticker"), c.get("sector")) for c in comp_before if c["status"] == "fail"}
        fails_after = [c for c in comp_after if c["status"] == "fail"]
        # A rebalance may leave a pre-existing breach smaller but not yet fixed (glide path): that is a warning.
        gating = pre + [c for c in fails_after if (c["rule"], c.get("ticker"), c.get("sector")) not in fails_before]
        gating += [
            {**c, "status": "warn", "detail": c["detail"] + " (pre-existing; reduced, not yet cured)"}
            for c in fails_after
            if (c["rule"], c.get("ticker"), c.get("sector")) in fails_before
        ]
        gating += [c for c in comp_after if c["status"] == "warn"]
        analytics = {
            "before": {
                "volatility_pct": before["volatility_annual_pct"],
                "var99_pct": before["var"]["var99"]["historical"]["pct"],
                "beta": before["beta_vs_benchmark"],
                "tracking_error_pct": before["tracking_error_pct"],
                "largest": f"{b.weights.index[0]} {100 * b.weights.iloc[0]:.1f}%",
                "compliance": worst(comp_before),
            },
            "after": {
                "volatility_pct": after["volatility_annual_pct"],
                "var99_pct": after["var"]["var99"]["historical"]["pct"],
                "beta": after["beta_vs_benchmark"],
                "tracking_error_pct": after["tracking_error_pct"],
                "largest": f"{nw.sort_values().index[-1]} {100 * nw.max():.1f}%",
                "compliance": worst(comp_after),
            },
        }
        summary = (
            f"{len(orders)} orders, ${sum(o['notional'] for o in orders) / 1e6:.2f}M gross: volatility "
            f"{analytics['before']['volatility_pct']}% -> {analytics['after']['volatility_pct']}%, "
            f"99% VaR {analytics['before']['var99_pct']}% -> {analytics['after']['var99_pct']}%, "
            f"largest {analytics['before']['largest']} -> {analytics['after']['largest']}; est. tax "
            f"${r.est_tax:,.0f}, est. trading cost ${r.est_cost:,.0f}. Compliance "
            f"{analytics['before']['compliance']} -> {analytics['after']['compliance']}."
        )
        params = {
            "tax_budget_usd": tax_budget_usd,
            "max_turnover_pct": max_turnover_pct,
            "max_volatility_pct": max_volatility_pct,
            "new_positions": cands,
        }
        prop = oms.create(
            conn,
            security.current().name,
            b,
            objective,
            params,
            orders,
            summary,
            r.est_tax,
            r.est_cost,
            np_clean(gating),
            np_clean(analytics),
        )
        if idempotency_key:
            conn.execute("UPDATE proposals SET idempotency_key=? WHERE id=?", (idempotency_key, prop["proposal_id"]))
        out_of_band = settings().approval_codes == "out_of_band"
        dq = quality(m)
        approvers = [
            dict(x) for x in conn.execute("SELECT name, title, role FROM approvers WHERE role != 'compliance'")
        ]
        return np_clean(
            {
                "proposal_id": prop["proposal_id"],
                "status": prop["status"],
                "summary": summary,
                "confirmation_code": None if out_of_band else prop["confirm_code"],
                "required_role": prop["required_role"],
                "eligible_approvers": [
                    x for x in approvers if oms.ROLE_RANK[x["role"]] >= oms.ROLE_RANK[prop["required_role"]]
                ],
                "approval_note": (
                    "The one-time code went to the approvers only (`meridian approvals`); ask the approver for it."
                    if out_of_band
                    else "Share the code with the approver; only call decide_proposal with a name and code the "
                    "user provides."
                )
                + " Warnings require an acknowledging note.",
                "data_quality": dq if not dq["ok"] else "ok",
                "pre_trade_compliance": gating,
                "analytics": analytics,
                "orders": [
                    {k: v for k, v in o.items() if k != "lots"} | ({"lots_sold": len(o["lots"])} if "lots" in o else {})
                    for o in orders
                ],
                "lots_selected": [
                    {"ticker": o["ticker"], **lot} for o in orders if o["side"] == "SELL" for lot in o["lots"]
                ],
                "est_tax_usd": round(r.est_tax),
                "est_trading_cost_usd": round(r.est_cost),
                "note": DISCLAIMER,
            }
        )


@tool(annotations=READ, title="Get a proposal")
def get_proposal(proposal_id: str) -> dict[str, Any]:
    """A rebalance proposal with orders, compliance, analytics and status. The confirmation code is never shown."""
    with session() as (conn, _):
        p = conn.execute("SELECT * FROM proposals WHERE id=?", (proposal_id,)).fetchone()
        if not p:
            raise ToolError(f"No proposal {proposal_id}.")
        d = {k: p[k] for k in p.keys() if k not in ("confirm_code", "payload", "holdings_fingerprint")}
        d["payload"] = json.loads(p["payload"])
        d["fills"] = [
            dict(r)
            for r in conn.execute(
                "SELECT f.* FROM fills f JOIN orders o ON o.id=f.order_id WHERE o.proposal_id=?", (proposal_id,)
            )
        ]
        return d


@tool(
    annotations=ToolAnnotations(
        read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False
    ),
    title="Approve or reject a proposal",
)
def decide_proposal(
    proposal_id: str,
    approver: Annotated[str, Field(description="Full name of the registered human approver")],
    confirmation_code: str,
    decision: Literal["approve", "reject"],
    note: str = "",
) -> dict[str, Any]:
    """Four-eyes sign-off. Approval checks the approver's authority (PM up to $5M gross, CIO above), segregation
    of duties, the one-time code, compliance warnings (need a note) and that holdings have not changed; then
    fills the orders on the PAPER venue, updates tax lots and cash, and records realised gains."""
    with session() as (conn, m):
        try:
            dq = quality(m)
            if decision == "approve" and dq["stale"]:
                raise oms.ApprovalError(
                    f"Market data is {dq['age_business_days']} business days old (limit {dq['max_age_business_days']});"
                    " fills would use stale prices. An admin must run refresh_market_data first. Nothing was executed."
                )
            res = oms.decide(
                conn,
                m,
                proposal_id,
                approver,
                confirmation_code,
                decision == "approve",
                note,
                max_drift_pct=settings().max_price_drift_pct,
            )
        except oms.ApprovalError as exc:
            # Logged under the real caller, not the name it claimed: an agent passing approver="Rahul Iyer" must
            # not leave an entry that reads as if Rahul acted.
            governance.audit(
                conn,
                security.current().name,
                "approval_attempt_refused",
                proposal_id,
                {"claimed_approver": approver, "decision": decision, "reason": str(exc)[:240]},
            )
            conn.commit()
            raise ToolError(str(exc)) from exc
        return np_clean({"proposal_id": proposal_id, **res})


@tool(annotations=READ, title="Trade blotter")
def get_trade_blotter(portfolio_id: PortfolioId, limit: Annotated[int, Field(ge=1, le=500)] = 50) -> dict[str, Any]:
    """Paper fills with slippage, and realised gains by tax term."""
    with session() as (conn, m):
        b = book_of(conn, m, portfolio_id)
        fills = [
            dict(r)
            for r in conn.execute("SELECT * FROM fills WHERE portfolio_id=? ORDER BY id DESC LIMIT ?", (b.id, limit))
        ]
        return {"portfolio": b.id, "fills": fills, "realized_gains_usd": oms.realized_summary(conn, b.id)}


# ---- research ------------------------------------------------------------------------------------------
@tool(annotations=READ, title="Backtest strategies")
async def backtest_strategies(
    ctx: Context,
    strategies: Annotated[
        list[Literal["equal_weight", "inverse_vol", "min_variance", "risk_parity", "momentum", "sixty_forty", "spy"]],
        Field(min_length=1, max_length=7),
    ],
    start: str = "2016-01-01",
    cost_bps: Annotated[float, Field(ge=0, le=100)] = 10.0,
) -> dict[str, Any]:
    """Walk-forward monthly backtests (no look-ahead) of portfolio construction rules on the stock universe, with
    trading costs: CAGR, volatility, Sharpe, Sortino, max drawdown, turnover and calendar-year returns."""
    try:
        pd.Timestamp(start)
    except ValueError as exc:
        raise ToolError("start must be a date like 2016-01-01") from exc
    m = load()

    def work():
        out = []
        for i, s in enumerate(strategies):
            out.append(backtest.run(m, s, start, None, cost_bps))
            cb = progress_cb(ctx, "strategies")
            if cb:
                cb(i + 1, len(strategies))
        return out

    res = await anyio.to_thread.run_sync(work)
    table = [
        {
            k: r[k]
            for k in ("strategy", "cagr_pct", "volatility_pct", "sharpe", "max_drawdown_pct", "annual_turnover_pct")
        }
        for r in res
    ]
    return np_clean(
        {
            "period": res[0]["period"],
            "comparison": sorted(table, key=lambda r: -r["sharpe"]),
            "details": res,
            "caveats": res[0]["caveats"],
        }
    )


# ---- governance & reporting -------------------------------------------------------------------------------
@tool(annotations=READ, title="Verify audit trail")
def verify_audit_trail(last_n: Annotated[int, Field(ge=0, le=200)] = 15) -> dict[str, Any]:
    """Re-hash the whole audit log to prove nothing was edited or deleted; show the latest entries."""
    with session() as (conn, _):
        v = governance.verify_audit(conn)
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT seq, ts, actor, action, target, detail, hash FROM audit_log ORDER BY seq DESC LIMIT ?",
                (last_n,),
            )
        ]
        for r in rows:
            r["detail"] = json.loads(r["detail"])
            r["hash"] = r["hash"][:16] + "..."
        return {**v, "latest": rows}


@tool(annotations=WRITE, title="Generate risk report")
def generate_risk_report(portfolio_id: PortfolioId) -> dict[str, Any]:
    """Write a self-contained HTML risk report (KPIs, risk vs weight, sector risk, crisis replays, VaR methods and
    backtest, factor exposure, compliance). Returns the file path."""
    with session() as (conn, m):
        b = book_of(conn, m, portfolio_id)
        a = analyze(m, b.weights, b.nav, b.benchmark, values=b.values)
        comp = check_holdings(
            b.weights, b.cash / b.nav, b.mandate, db.restricted(conn), a["var"]["var99"]["historical"]["pct"]
        )
        info = {
            "id": b.id,
            "name": b.name,
            "client": b.client,
            "mandate": b.mandate["name"],
            "nav": b.nav,
            "as_of": str(b.as_of.date()),
            "positions": len(b.values),
        }
        path = render(
            settings().firm,
            info,
            np_clean(public(a)),
            np_clean(stress.historical(m, b.values, b.nav, b.benchmark)),
            np_clean(comp),
            np_clean(var_backtest(m, b.weights)),
            settings().report_dir,
        )
        governance.audit(conn, security.current().name, "report_generated", b.id, {"path": path.name})
        return {"path": str(path), "uri": path.as_uri()}


@tool(
    role="admin",
    annotations=ToolAnnotations(
        read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
    ),
    title="Reset demo data",
)
def reset_demo_data(confirm: bool = False) -> dict[str, Any]:
    """Restore the three demo portfolios and wipe proposals, fills and the audit log."""
    if not confirm:
        raise ToolError("Pass confirm=true. This deletes all proposals, fills and the audit log.")
    db.reset(settings().db_path)
    return {"status": "reset"}


# ---- resources & prompts -----------------------------------------------------------------------------------
@mcp.resource(
    "meridian://universe",
    name="universe",
    mime_type="application/json",
    description="Research universe: tickers, names, sectors, asset classes",
)
def res_universe() -> str:
    return json.dumps(list(META.values()), indent=2)


@mcp.resource(
    "meridian://portfolios/{portfolio_id}",
    name="portfolio",
    mime_type="application/json",
    description="Holdings and tax lots of one portfolio",
)
def res_portfolio(portfolio_id: str) -> str:
    return json.dumps(get_portfolio(portfolio_id), indent=2, default=str)


@mcp.resource(
    "meridian://restricted-list",
    name="restricted-list",
    mime_type="application/json",
    description="Firm restricted list",
)
def res_restricted() -> str:
    with session() as (conn, _):
        return json.dumps(list(db.restricted(conn).values()), indent=2)


@mcp.resource(
    "meridian://audit/recent",
    name="audit",
    mime_type="application/json",
    description="Latest audit entries with chain verification",
)
def res_audit() -> str:
    return json.dumps(verify_audit_trail(25), indent=2, default=str)


@mcp.prompt(title="Morning risk briefing")
def morning_risk_briefing(portfolio_id: str) -> str:
    """Daily risk note for one portfolio."""
    return (
        f"Write the morning risk briefing for {portfolio_id}. Use get_market_snapshot, analyze_portfolio_risk, "
        "check_compliance and stress_test_portfolio. Cover: overnight market moves that matter for this book, "
        "volatility and 99% VaR vs the limit, the three biggest risk contributors (risk share vs weight), any "
        "breaches, and the worst crisis replay. 250 words, numbers first, no recommendations to buy or sell "
        "specific securities."
    )


@mcp.prompt(title="Concentrated position plan")
def concentrated_position_plan(portfolio_id: str = "FDR-03") -> str:
    """Tax-aware diversification plan for a concentrated, low-basis holding."""
    return (
        f"Prepare a diversification analysis for {portfolio_id}. Use get_portfolio, analyze_portfolio_risk, "
        "stress_test_portfolio and tax_vs_risk_frontier. Show what the concentrated position contributes to "
        "risk, how it fared in the DeepSeek (Jan 2025) and 2022 replays, and the tax-vs-risk frontier as a "
        "table. Then call propose_rebalance with objective=min_risk at the tax budget where the frontier's "
        "marginal risk reduction per tax dollar starts falling, and explain the lot selection. Present it as "
        "options for the client's adviser, and do not approve anything."
    )


@mcp.prompt(title="Investment committee memo")
def investment_committee_memo() -> str:
    """Firm-wide risk memo across all portfolios plus a strategy research appendix."""
    return (
        "Draft the monthly investment committee risk memo. list_portfolios, then for each: risk, compliance, "
        "worst stress replay and VaR backtest zone. Appendix: backtest_strategies for equal_weight, "
        "min_variance, risk_parity and spy since 2016, with the caveats. One page, tables welcome."
    )
