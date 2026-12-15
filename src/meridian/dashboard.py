"""Live desk dashboard: watch the agents work, and act as the human desk.

`meridian ui` serves it on http://127.0.0.1:8767. It reads the same SQLite file the MCP server writes, so any
agent session (Claude Code, Claude Desktop, scripts/demo.py) shows up as it happens.

The page is also an MCP client. Approvals and what-if shocks go through Meridian's own tools over an MCP
session as the principal `desk` (same checks, audit log and activity feed as any agent). The trading halt is
deliberately not an MCP tool: no agent can lift it; only the desk sets it here.
"""

from __future__ import annotations

import json
import os
from importlib import resources

import numpy as np
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import db, governance, security, stress
from .book import load_book
from .compliance import check_holdings, np_clean, worst
from .config import settings
from .market import META, load
from .risk import analyze, risk_contributions

_cache: dict[tuple, dict] = {}


def _conn():
    return db.connect(settings().db_path)


def _tape(m) -> list[dict]:
    key = ("tape", str(m.last_date()))
    if key not in _cache:
        out = []
        for t in ["SPY", "QQQ", "IWM", "NVDA", "AAPL", "MSFT", "TLT", "GLD", "USO"]:
            s = m.prices[t].dropna()
            out.append(
                {
                    "t": t,
                    "px": round(float(s.iloc[-1]), 2),
                    "d1": round(100 * float(s.iloc[-1] / s.iloc[-2] - 1), 2),
                    "m1": round(100 * float(s.iloc[-1] / s.iloc[-22] - 1), 2),
                }
            )
        _cache[key] = out
    return _cache[key]


def _book_view(conn, m, pid: str) -> dict:
    fp = db.holdings_fingerprint(conn, pid)
    key = ("book", pid, fp, str(m.last_date()))
    if key in _cache:
        return _cache[key]
    b = load_book(conn, pid, m)
    a = analyze(m, b.weights, b.nav, b.benchmark, values=b.values)
    rs = db.restricted(conn)
    comp = check_holdings(b.weights, b.cash / b.nav, b.mandate, rs, a["var"]["var99"]["historical"]["pct"])
    rc = {r["ticker"]: r["pct_of_risk"] for r in a["top_risk_contributors"]}
    full = risk_contributions(b.weights, a["_cov"])
    rows = b.summary_rows()
    for r in rows:
        r["risk_pct"] = (
            round(100 * float(full.loc[r["ticker"], "pct_of_risk"]), 1)
            if r["ticker"] in full.index
            else rc.get(r["ticker"])
        )
        r["restricted"] = rs.get(r["ticker"], {}).get("scope")
    v = {
        "id": b.id,
        "name": b.name,
        "client": b.client,
        "mandate": b.mandate,
        "benchmark": b.benchmark,
        "nav": round(b.nav),
        "cash_pct": round(100 * b.cash / b.nav, 2),
        "fingerprint": fp,
        "embedded_tax": round(b.embedded_tax()),
        "holdings": rows,
        "sectors": {k: round(100 * x, 1) for k, x in b.sector_weights().items()},
        "risk": {
            "vol": a["volatility_annual_pct"],
            "beta": a["beta_vs_benchmark"],
            "te": a["tracking_error_pct"],
            "var": {k: a["var"]["var99"][k]["pct"] for k in a["var"]["var99"]},
            "var95": a["var"]["var95"]["historical"]["pct"],
            "var99_usd": a["var"]["var99"]["historical"]["usd"],
            "es99": a["var"]["es99"]["pct"],
            "div_ratio": a.get("diversification_ratio"),
            "eff_n": a.get("effective_number_of_positions"),
            "max_dd": a["drawdown_current_weights"]["max_drawdown_pct"],
            "dd_now": a["drawdown_current_weights"]["current_drawdown_pct"],
            "factors": {k: x["beta"] for k, x in a["factors"].get("betas", {}).items()},
            "r2": a["factors"].get("r_squared"),
            "sector_risk": a["sector_risk"],
        },
        "stress": [
            {
                "name": s["name"],
                "window": s["window"],
                "pnl": s["pnl_usd"],
                "pct": s["pnl_pct_nav"],
                "bench": s["benchmark_return_pct"],
            }
            for s in stress.historical(m, b.values, b.nav, b.benchmark)
        ],
        "compliance": comp,
        "status": worst(comp),
    }
    v = np_clean(v)
    _cache[key] = v
    return v


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _agents(conn) -> list[dict]:
    """Who is plugged in right now: open MCP sessions whose server process is still running."""
    out: dict[str, dict] = {}
    for r in conn.execute("SELECT actor, tool, args, ts FROM tool_calls ORDER BY id"):
        a = out.setdefault(r["actor"], {"actor": r["actor"], "pids": set(), "calls": 0, "last": None})
        if r["tool"] in ("__connect__", "__disconnect__"):
            pid = json.loads(r["args"] or "{}").get("pid")
            (a["pids"].add if r["tool"] == "__connect__" else a["pids"].discard)(pid)
        elif not r["tool"].startswith("__"):
            a["calls"] += 1
            a["last"] = r["ts"]
    res = []
    for a in out.values():
        live = [p for p in a["pids"] if isinstance(p, int) and _alive(p)]
        res.append({"actor": a["actor"], "sessions": len(live), "calls": a["calls"], "last": a["last"]})
    return res


async def state(request: Request) -> JSONResponse:
    after = int(request.query_params.get("after", 0))
    m = load()
    with _conn() as conn:
        pfs = []
        for (pid,) in conn.execute("SELECT id FROM portfolios ORDER BY id"):
            v = _book_view(conn, m, pid)
            top = max(v["holdings"], key=lambda r: r["weight_pct"])
            pfs.append(
                {
                    "id": pid,
                    "name": v["name"],
                    "nav": v["nav"],
                    "vol": v["risk"]["vol"],
                    "var99": v["risk"]["var"]["historical"],
                    "es99": v["risk"]["es99"],
                    "beta": v["risk"]["beta"],
                    "bench": v["benchmark"],
                    "n": len(v["holdings"]),
                    "top": f"{top['ticker']} {top['weight_pct']:.1f}%",
                    "cash": v["cash_pct"],
                    "tax": v["embedded_tax"],
                    "status": v["status"],
                    "fp": v["fingerprint"],
                    "breaches": sum(c["status"] == "fail" for c in v["compliance"]),
                }
            )
        calls = [
            dict(r) for r in conn.execute("SELECT * FROM tool_calls WHERE id > ? ORDER BY id DESC LIMIT 60", (after,))
        ][::-1]
        for c in calls:
            c["args"] = json.loads(c["args"] or "{}")
        stats = dict(
            conn.execute(
                "SELECT COUNT(*) n, COALESCE(SUM(1-ok),0) err, COALESCE(AVG(ms),0) ms, MAX(ts) last FROM tool_calls "
                "WHERE tool NOT LIKE '\\_\\_%' ESCAPE '\\'"
            ).fetchone()
        )
        props = [
            dict(r)
            for r in conn.execute(
                "SELECT id, portfolio_id, objective, gross_notional, est_tax, required_role, compliance_status, "
                "status, decided_by, created_at FROM proposals ORDER BY created_at DESC LIMIT 8"
            )
        ]
        audit = governance.verify_audit(conn)
        chain = [
            dict(r)
            for r in conn.execute(
                "SELECT seq, ts, actor, action, target, hash FROM audit_log ORDER BY seq DESC LIMIT 10"
            )
        ]
        agents = _agents(conn)
        fills = conn.execute("SELECT COUNT(*) FROM fills").fetchone()[0]
        pending = []
        for r in conn.execute(
            "SELECT id, portfolio_id, summary, gross_notional, est_tax, required_role, compliance_status, created_by,"
            " created_at, payload FROM proposals WHERE status='pending_approval' ORDER BY created_at DESC LIMIT 6"
        ):
            orders = json.loads(r["payload"])["orders"]
            pending.append(
                {
                    **{k: r[k] for k in r.keys() if k != "payload"},
                    "orders": [
                        {"ticker": o["ticker"], "side": o["side"], "notional": o["notional"]}
                        for o in sorted(orders, key=lambda o: -o["notional"])
                    ],
                }
            )
        approvers = [
            dict(r) for r in conn.execute("SELECT name, title, role FROM approvers WHERE role != 'compliance'")
        ]
        h = db.trading_halt(conn)
    return JSONResponse(
        {
            "as_of": str(m.last_date().date()),
            "db": settings().db_path.name,
            "universe": len(META),
            "portfolios": pfs,
            "calls": calls,
            "stats": stats,
            "proposals": props,
            "audit": audit,
            "chain": chain,
            "fills": fills,
            "agents": agents,
            "tape": _tape(m),
            "pending": pending,
            "approvers": approvers,
            "halt": h,
        }
    )


async def portfolio(request: Request) -> JSONResponse:
    pid = request.path_params["pid"].upper()
    m = load()
    with _conn() as conn:
        try:
            return JSONResponse(_book_view(conn, m, pid))
        except KeyError:
            return JSONResponse({"error": f"unknown portfolio {pid}"}, status_code=404)


# ---- desk actions ------------------------------------------------------------------------------------------
DESK = security.Principal("desk", "trader", "dashboard")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}


def _local_request(request: Request) -> str | None:
    """Reject cross-site requests: the page has no login, so only same-origin calls from this machine count."""
    if request.headers.get("x-meridian-desk") != "1":
        return "missing desk header"
    origin = request.headers.get("origin")
    host = request.headers.get("host", "").rsplit(":", 1)[0]
    if origin and origin.split("//", 1)[-1].rsplit(":", 1)[0] not in LOCAL_HOSTS:
        return "cross-origin request refused"
    if host not in LOCAL_HOSTS and os.environ.get("MERIDIAN_UI_PUBLIC") != "1":
        return "desk actions are local-only"
    return None


async def _as_desk(tool: str, args: dict) -> tuple[bool, dict | str]:
    """Call a Meridian tool over a real MCP session as the human desk."""
    from mcp import Client

    from .server import mcp

    token = security._current.set(DESK)
    try:
        async with Client(mcp) as c:
            r = await c.call_tool(tool, args)
    finally:
        security._current.reset(token)
    if r.is_error:
        return False, r.content[0].text.removeprefix(f"Error executing tool {tool}: ")
    return True, r.structured_content


async def _body(request: Request) -> dict:
    try:
        b = await request.json()
    except ValueError:
        return {}
    return b if isinstance(b, dict) else {}


async def decide(request: Request) -> JSONResponse:
    if err := _local_request(request):
        return JSONResponse({"ok": False, "error": err}, status_code=403)
    b = await _body(request)
    pid, approver = str(b.get("proposal_id", "")), str(b.get("approver", ""))
    decision = "reject" if b.get("decision") == "reject" else "approve"
    with _conn() as conn:
        row = conn.execute("SELECT confirm_code FROM proposals WHERE id=?", (pid,)).fetchone()
        names = {r[0] for r in conn.execute("SELECT name FROM approvers")}
    if not row:
        return JSONResponse({"ok": False, "error": f"No proposal {pid}."}, status_code=404)
    if approver not in names:
        return JSONResponse({"ok": False, "error": "Pick a registered approver."}, status_code=400)
    # The desk is the approvers' out-of-band channel: the code is read here, server-side, and never shown
    # to any agent. The approver's own authority, limits and stale checks still run inside decide_proposal.
    ok, res = await _as_desk(
        "decide_proposal",
        {
            "proposal_id": pid,
            "approver": approver,
            "confirmation_code": row["confirm_code"] or "",
            "decision": decision,
            "note": str(b.get("note") or "")[:300],
        },
    )
    return JSONResponse({"ok": ok, "result": res} if ok else {"ok": False, "error": res})


async def shock(request: Request) -> JSONResponse:
    if err := _local_request(request):
        return JSONResponse({"ok": False, "error": err}, status_code=403)
    b = await _body(request)
    try:
        pct = float(b.get("pct", 0))
    except (TypeError, ValueError):
        pct = 0.0
    driver = str(b.get("driver", "QQQ")).upper()
    ok, res = await _as_desk(
        "run_custom_shock",
        {
            "portfolio_id": str(b.get("portfolio_id", "FDR-03")),
            "shocks": {driver: pct},
            "label": f"{driver} {pct:+.0f}%",
        },
    )
    return JSONResponse({"ok": ok, "result": res} if ok else {"ok": False, "error": res})


async def halt(request: Request) -> JSONResponse:
    if err := _local_request(request):
        return JSONResponse({"ok": False, "error": err}, status_code=403)
    b = await _body(request)
    reason = str(b.get("reason") or "").strip()[:200] if b.get("halted") else None
    if b.get("halted") and not reason:
        reason = "kill switch pressed on the desk"
    with _conn() as conn:
        db.set_trading_halt(conn, reason, "desk")
        conn.commit()
    return JSONResponse({"ok": True, "halted": bool(reason)})


async def index(request: Request) -> HTMLResponse:
    return HTMLResponse(resources.files("meridian").joinpath("ui.html").read_text())


def app() -> Starlette:
    np.seterr(all="ignore")
    db.ensure(settings().db_path)
    return Starlette(
        routes=[
            Route("/", index),
            Route("/api/state", state),
            Route("/api/portfolio/{pid}", portfolio),
            Route("/api/decide", decide, methods=["POST"]),
            Route("/api/shock", shock, methods=["POST"]),
            Route("/api/halt", halt, methods=["POST"]),
            Mount("/static", StaticFiles(directory=str(resources.files("meridian") / "static")), name="static"),
        ]
    )
