"""Mandate and firm-policy compliance, for current holdings (post-trade) and proposed orders (pre-trade)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .market import META, Market

NON_EQUITY_SECTORS = {"Broad Market", "Fixed Income", "Commodities"}


def _rule(rule: str, status: str, detail: str, **kw) -> dict:
    return {"rule": rule, "status": status, "detail": detail, **kw}


def check_holdings(
    weights: pd.Series, cash_w: float, mandate: dict, restricted: dict[str, dict], var99_pct: float | None = None
) -> list[dict]:
    out = []
    for t, w in weights.items():
        etf = META[t]["asset_class"] == "etf"
        lim = mandate["max_etf_position_pct" if etf else "max_position_pct"] / 100
        if etf and not mandate["allow_etfs"]:
            out.append(_rule("asset_class", "fail", f"{t}: ETFs are not allowed in this mandate", ticker=t))
        if w > lim + 1e-6:
            out.append(
                _rule(
                    "max_position",
                    "fail",
                    f"{t} is {100 * w:.1f}% of NAV; limit {100 * lim:.0f}%",
                    ticker=t,
                    value=round(100 * w, 2),
                    limit=round(100 * lim, 2),
                )
            )
    eq_sectors = weights.groupby([META[t]["sector"] for t in weights.index]).sum()
    for s, w in eq_sectors.items():
        if s in NON_EQUITY_SECTORS:
            continue
        if w > mandate["max_sector_pct"] / 100 + 1e-6:
            out.append(
                _rule(
                    "max_sector",
                    "fail",
                    f"{s} is {100 * w:.1f}% of NAV; limit {mandate['max_sector_pct']:.0f}%",
                    sector=s,
                    value=round(100 * w, 2),
                    limit=mandate["max_sector_pct"],
                )
            )
    fi = float(eq_sectors.get("Fixed Income", 0.0))
    if not (mandate["min_fixed_income_pct"] / 100 - 1e-6 <= fi <= mandate["max_fixed_income_pct"] / 100 + 1e-6):
        out.append(
            _rule(
                "fixed_income_range",
                "fail",
                f"Fixed income is {100 * fi:.1f}%; range {mandate['min_fixed_income_pct']:.0f}-"
                f"{mandate['max_fixed_income_pct']:.0f}%",
                value=round(100 * fi, 2),
            )
        )
    if not (mandate["min_cash_pct"] / 100 - 1e-6 <= cash_w <= mandate["max_cash_pct"] / 100 + 1e-6):
        out.append(
            _rule(
                "cash_range",
                "fail",
                f"Cash is {100 * cash_w:.1f}%; range {mandate['min_cash_pct']:.0f}-{mandate['max_cash_pct']:.0f}%",
                value=round(100 * cash_w, 2),
            )
        )
    for t in weights.index:
        if t in restricted:
            r = restricted[t]
            out.append(
                _rule(
                    "restricted_holding",
                    "warn",
                    f"{t} is on the firm restricted list ({r['scope']}): {r['reason']}. "
                    + (
                        "Position is frozen; no trading until " + r["until"]
                        if r["scope"] == "no_trade"
                        else "Holding allowed, no new buys."
                    ),
                    ticker=t,
                )
            )
    if var99_pct is not None and var99_pct > mandate["max_var99_pct"]:
        out.append(
            _rule(
                "var_limit",
                "fail",
                f"1-day 99% VaR {var99_pct:.2f}% of NAV exceeds the {mandate['max_var99_pct']:.1f}% limit",
                value=round(var99_pct, 3),
            )
        )
    if not out:
        out.append(_rule("all", "pass", "All mandate and firm rules pass."))
    return out


def check_orders(
    orders: list[dict],
    market: Market,
    mandate: dict,
    restricted: dict[str, dict],
    recent_loss_sales: dict[str, str],
    today: date,
) -> list[dict]:
    """Pre-trade checks on individual orders."""
    out = []
    for o in orders:
        t, side, notional = o["ticker"], o["side"], o["notional"]
        r = restricted.get(t)
        if r and (r["scope"] == "no_trade" or side == "BUY"):
            out.append(_rule("restricted_list", "fail", f"{side} {t} blocked: {r['reason']}", ticker=t))
        adv = market.adv_usd(t)
        if adv and notional > mandate["max_adv_participation"] * adv:
            out.append(
                _rule(
                    "liquidity",
                    "fail",
                    f"{side} {t} ${notional:,.0f} is {100 * notional / adv:.1f}% of ADV; "
                    f"limit {100 * mandate['max_adv_participation']:.0f}%",
                    ticker=t,
                )
            )
        if side == "BUY" and t in recent_loss_sales:
            sold = recent_loss_sales[t]
            if today - date.fromisoformat(sold) <= timedelta(days=30):
                out.append(
                    _rule(
                        "wash_sale",
                        "warn",
                        f"Buying {t} within 30 days of a loss sale on {sold}: the loss would be disallowed for tax",
                        ticker=t,
                    )
                )
        if side == "BUY" and META[t]["asset_class"] == "etf" and not mandate["allow_etfs"]:
            out.append(_rule("asset_class", "fail", f"{t}: ETFs not allowed", ticker=t))
    return out


def worst(results: list[dict]) -> str:
    s = {r["status"] for r in results}
    return "fail" if "fail" in s else "warn" if "warn" in s else "pass"


def np_clean(x):
    if isinstance(x, dict):
        return {k: np_clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [np_clean(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x
