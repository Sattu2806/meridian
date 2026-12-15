"""Paper order management: proposals, four-eyes approval, simulated execution, lot accounting."""

from __future__ import annotations

import hmac
import json
import secrets
import sqlite3
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from . import db
from .book import Book
from .governance import _canon, audit, now
from .market import Market
from .optimize import COMMISSION_BPS, Result, half_spread_bps

PM_LIMIT = 5_000_000  # gross notional a PM may approve alone; above it the CIO must sign
ROLE_RANK = {"pm": 1, "cio": 2}


class ApprovalError(Exception):
    pass


def orders_from_result(market: Market, r: Result) -> list[dict]:
    orders = []
    for t, g in r.sells.groupby("ticker"):
        orders.append(
            {
                "ticker": t,
                "side": "SELL",
                "shares": float(g["sell_shares"].sum()),
                "ref_price": round(float(g["price"].iloc[0]), 4),
                "notional": round(float(g["sell_usd"].sum()), 2),
                "est_tax": round(float(g["tax"].sum()), 2),
                "lots": [
                    {
                        "lot_id": int(x.id),
                        "shares": float(x.sell_shares),
                        "acquired": x.acquired,
                        "term": x.term,
                        "cost_per_share": round(float(x.cost_per_share), 4),
                    }
                    for x in g.itertuples()
                ],
            }
        )
    for t, usd in r.buys.items():
        px = market.last_price(t)
        orders.append(
            {
                "ticker": t,
                "side": "BUY",
                "shares": float(np.floor(float(usd) / px)),
                "ref_price": round(px, 4),
                "notional": round(float(usd), 2),
            }
        )
    return orders


def recent_loss_sales(conn: sqlite3.Connection, pid: str) -> dict[str, str]:
    rows = conn.execute(
        "SELECT ticker, MAX(trade_date) FROM realized WHERE portfolio_id=? AND gain < 0 GROUP BY ticker", (pid,)
    ).fetchall()
    return {r[0]: r[1] for r in rows}


def create(
    conn: sqlite3.Connection,
    actor: str,
    book: Book,
    objective: str,
    params: dict,
    orders: list[dict],
    summary: str,
    est_tax: float,
    est_cost: float,
    compliance: list[dict],
    analytics: dict,
) -> dict:
    pid = f"RB-{datetime.now(UTC):%y%m%d}-{secrets.token_hex(2).upper()}"
    code = secrets.token_hex(3).upper()
    gross = sum(o["notional"] for o in orders)
    role = "pm" if gross <= PM_LIMIT else "cio"
    status_c = (
        "fail"
        if any(c["status"] == "fail" for c in compliance)
        else "warn"
        if any(c["status"] == "warn" for c in compliance)
        else "pass"
    )
    status = "blocked" if status_c == "fail" else "pending_approval"
    payload = {
        "objective": objective,
        "params": params,
        "orders": orders,
        "pre_trade_compliance": compliance,
        "analytics": analytics,
    }
    conn.execute(
        """INSERT INTO proposals(id,portfolio_id,objective,payload,summary,gross_notional,est_tax,est_cost,
           required_role,confirm_code,holdings_fingerprint,compliance_status,status,created_by,created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            pid,
            book.id,
            objective,
            _canon(payload),
            summary,
            gross,
            est_tax,
            est_cost,
            role,
            code,
            db.holdings_fingerprint(conn, book.id),
            status_c,
            status,
            actor,
            now(),
        ),
    )
    audit(
        conn,
        actor,
        "rebalance_proposed",
        pid,
        {
            "portfolio": book.id,
            "objective": objective,
            "gross_notional": round(gross, 2),
            "orders": len(orders),
            "compliance": status_c,
            "status": status,
        },
    )
    return {
        "proposal_id": pid,
        "confirm_code": code if status != "blocked" else None,
        "required_role": role,
        "status": status,
        "gross_notional": gross,
        "compliance_status": status_c,
    }


def _fill_price(market: Market, t: str, side: str, notional: float) -> tuple[float, float]:
    ref = market.last_price(t)
    adv = max(market.adv_usd(t), 1.0)
    vol_d = float(market.returns[t].tail(60).std())
    impact_bps = 1e4 * 0.5 * vol_d * np.sqrt(notional / adv)  # square-root law
    slip = half_spread_bps(adv) + impact_bps
    return ref * (1 + slip / 1e4) if side == "BUY" else ref * (1 - slip / 1e4), slip


def decide(
    conn: sqlite3.Connection,
    market: Market,
    proposal_id: str,
    approver: str,
    code: str,
    approve: bool,
    note: str = "",
    max_drift_pct: float = 0,
) -> dict:
    p = conn.execute("SELECT * FROM proposals WHERE id=?", (proposal_id,)).fetchone()
    if not p:
        raise ApprovalError(f"No proposal {proposal_id}.")
    if p["status"] == "blocked":
        raise ApprovalError("This proposal failed pre-trade compliance and cannot be approved. Re-run the optimiser.")
    if p["status"] != "pending_approval":
        raise ApprovalError(f"Proposal {proposal_id} is already {p['status']}; nothing was changed.")
    a = conn.execute("SELECT * FROM approvers WHERE name=?", (approver,)).fetchone()
    if not a:
        names = ", ".join(r[0] for r in conn.execute("SELECT name FROM approvers"))
        raise ApprovalError(f"'{approver}' is not a registered approver. Registered: {names}.")
    if approver == p["created_by"]:
        raise ApprovalError("Segregation of duties: the proposer cannot approve its own trades.")
    if not hmac.compare_digest(code.strip().upper(), p["confirm_code"] or ""):
        raise ApprovalError("Confirmation code does not match. Nothing was executed.")
    if not approve:
        conn.execute(
            "UPDATE proposals SET status='rejected', decided_by=?, decided_at=?, note=? WHERE id=?",
            (approver, now(), note, proposal_id),
        )
        audit(conn, approver, "rebalance_rejected", proposal_id, {"note": note})
        return {"status": "rejected"}
    if a["role"] not in ROLE_RANK:
        raise ApprovalError(f"{approver} ({a['title']}) oversees compliance and cannot approve trades.")
    if ROLE_RANK[a["role"]] < ROLE_RANK[p["required_role"]]:
        audit(
            conn,
            approver,
            "approval_denied_authority",
            proposal_id,
            {"role": a["role"], "required": p["required_role"]},
        )
        raise ApprovalError(
            f"{approver} ({a['title']}) can approve up to ${PM_LIMIT:,.0f} gross; this rebalance is "
            f"${p['gross_notional']:,.0f} and needs the CIO."
        )
    if p["compliance_status"] == "warn" and not note.strip():
        raise ApprovalError("Pre-trade compliance raised warnings; approve with a note acknowledging them.")
    if db.holdings_fingerprint(conn, p["portfolio_id"]) != p["holdings_fingerprint"]:
        conn.execute("UPDATE proposals SET status='stale' WHERE id=?", (proposal_id,))
        audit(conn, approver, "rebalance_stale", proposal_id, {})
        raise ApprovalError("Holdings changed since this proposal was built. Re-run the optimiser.")

    payload = json.loads(p["payload"])
    if max_drift_pct:
        moved = [
            (o["ticker"], 100 * (market.last_price(o["ticker"]) / o["ref_price"] - 1))
            for o in payload["orders"]
            if o.get("ref_price")
        ]
        moved = [(t, d) for t, d in moved if abs(d) > max_drift_pct]
        if moved:
            conn.execute("UPDATE proposals SET status='stale' WHERE id=?", (proposal_id,))
            audit(conn, approver, "rebalance_stale_prices", proposal_id, {"moved": {t: round(d, 2) for t, d in moved}})
            worst_t, worst_d = max(moved, key=lambda x: abs(x[1]))
            raise ApprovalError(
                f"Prices moved since this proposal was built ({worst_t} {worst_d:+.1f}%, limit {max_drift_pct}%). "
                "Re-run the optimiser on current prices."
            )
    pid = p["portfolio_id"]
    trade_date = str(market.last_date().date())
    cash_delta, fills, shortfall = 0.0, [], 0.0
    for i, o in enumerate(sorted(payload["orders"], key=lambda x: x["side"] != "SELL"), 1):
        oid = f"{proposal_id}-{i:02d}"
        t, side = o["ticker"], o["side"]
        ref = market.last_price(t)
        shares = float(o["shares"])
        if shares <= 0:
            continue
        price, slip = _fill_price(market, t, side, shares * ref)
        comm = shares * price * COMMISSION_BPS / 1e4
        conn.execute(
            "INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?)",
            (oid, proposal_id, pid, t, side, shares, ref, "filled", now()),
        )
        conn.execute(
            "INSERT INTO fills(order_id,portfolio_id,ticker,side,shares,price,ref_price,slippage_bps,"
            "commission,filled_at,trade_date) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (oid, pid, t, side, shares, price, ref, slip, comm, now(), trade_date),
        )
        shortfall += abs(price - ref) * shares + comm
        if side == "SELL":
            for lot in o["lots"]:
                row = conn.execute("SELECT * FROM lots WHERE id=?", (lot["lot_id"],)).fetchone()
                n = min(lot["shares"], row["shares"])
                conn.execute("UPDATE lots SET shares = shares - ? WHERE id=?", (n, lot["lot_id"]))
                gain = n * (price - row["cost_per_share"])
                conn.execute(
                    "INSERT INTO realized(portfolio_id,ticker,lot_id,shares,proceeds,cost,gain,term,trade_date)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    (pid, t, lot["lot_id"], n, n * price, n * row["cost_per_share"], gain, lot["term"], trade_date),
                )
            cash_delta += shares * price - comm
        else:
            conn.execute(
                "INSERT INTO lots(portfolio_id,ticker,shares,cost_per_share,acquired) VALUES (?,?,?,?,?)",
                (pid, t, shares, price, trade_date),
            )
            cash_delta -= shares * price + comm
        fills.append(
            {
                "order_id": oid,
                "ticker": t,
                "side": side,
                "shares": shares,
                "fill_price": round(price, 4),
                "slippage_bps": round(slip, 2),
            }
        )
        audit(
            conn,
            approver,
            "order_filled",
            oid,
            {"ticker": t, "side": side, "shares": shares, "price": round(price, 4), "paper": True},
        )
    conn.execute("UPDATE portfolios SET cash = cash + ? WHERE id=?", (cash_delta, pid))
    conn.execute(
        "UPDATE proposals SET status='executed', decided_by=?, decided_at=?, note=? WHERE id=?",
        (approver, now(), note, proposal_id),
    )
    audit(
        conn,
        approver,
        "rebalance_executed",
        proposal_id,
        {"fills": len(fills), "implementation_shortfall": round(shortfall, 2), "cash_delta": round(cash_delta, 2)},
    )
    return {
        "status": "executed",
        "venue": "PAPER (simulated fills at last close + spread + sqrt-law impact)",
        "fills": fills,
        "implementation_shortfall_usd": round(shortfall, 2),
        "cash_change_usd": round(cash_delta, 2),
    }


def realized_summary(conn: sqlite3.Connection, pid: str) -> dict:
    df = pd.read_sql_query("SELECT * FROM realized WHERE portfolio_id=?", conn, params=(pid,))
    if df.empty:
        return {"short_term": 0, "long_term": 0}
    g = df.groupby("term")["gain"].sum()
    return {"short_term": round(float(g.get("short", 0))), "long_term": round(float(g.get("long", 0)))}
