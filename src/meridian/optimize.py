"""Tax-aware, cost-aware rebalancing as a convex program (CVXPY + Clarabel).

Decision variables are dollars sold from each individual *tax lot* and dollars bought of each
security, so the optimiser picks which lots to sell (high-basis lots first, harvesting losses
where it can) instead of selling pro rata. Objectives:

  comply_min_change   fix mandate breaches while moving as little (in tracking-error terms) as possible
  min_risk            lowest volatility the constraints and tax budget allow
  track_benchmark     lowest tracking error to the benchmark ETF
  risk_parity         move towards equal risk contribution (via the convex log-barrier form)

Costs: commission + half-spread (linear) and square-root-style market impact (quadratic in the
participation rate). Taxes: short- and long-term rates on realised gains per lot.
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd

from .book import Book
from .compliance import NON_EQUITY_SECTORS
from .market import META, Market
from .risk import covariance, window

COMMISSION_BPS = 1.0
IMPACT_COEF = 0.1  # cost ~ coef * vol_daily * (trade / ADV) per $ traded


@dataclass
class Result:
    status: str
    sells: pd.DataFrame  # lot-level
    buys: pd.Series  # ticker -> $
    new_values: pd.Series
    new_cash: float
    est_tax: float
    est_cost: float
    turnover: float


def half_spread_bps(adv: float) -> float:
    return 1.0 if adv > 1e9 else 2.0 if adv > 2e8 else 5.0 if adv > 5e7 else 10.0


def shrink(C: pd.DataFrame, delta: float = 0.2) -> pd.DataFrame:
    d = np.diag(np.diag(C.values))
    return pd.DataFrame((1 - delta) * C.values + delta * d, index=C.index, columns=C.columns)


def rebalance(
    book: Book,
    market: Market,
    restricted: dict[str, dict],
    objective: str = "comply_min_change",
    candidates: list[str] | None = None,
    tax_budget: float | None = None,
    max_turnover_pct: float | None = None,
    max_vol_pct: float | None = None,
    target_cash_pct: float | None = None,
    tax_aversion: float = 1.0,
) -> Result:
    m = book.mandate
    nav = book.nav
    held = list(book.values.index)
    U = sorted(set(held) | set(candidates or []))
    if not m["allow_etfs"]:
        U = [t for t in U if META[t]["asset_class"] != "etf" or t in held]
    R = window(market, sorted(set(U) | {book.benchmark}), 504)
    Cfull = shrink(covariance(R))
    C = Cfull.loc[U, U].values
    C = (C + C.T) / 2 + 1e-8 * np.eye(len(U))
    idx = {t: i for i, t in enumerate(U)}
    n = len(U)

    lots = book.lots.reset_index(drop=True)
    L = len(lots)
    v0 = np.array([book.values.get(t, 0.0) for t in U])
    w0 = v0 / nav
    lot_of = np.zeros((n, L))
    for j, r in lots.iterrows():
        lot_of[idx[r["ticker"]], j] = 1.0
    gainfrac = (lots["gain"] / lots["value"]).fillna(0).values
    rate = np.where(lots["term"] == "short", book.st_rate, book.lt_rate)
    tax_per_dollar = np.clip(gainfrac, 0, None) * rate  # losses earn no credit: avoids wash-sale churn

    adv = np.array([max(market.adv_usd(t), 1.0) for t in U])
    vol_d = np.sqrt(np.diag(C) / 252)
    lin = (COMMISSION_BPS + np.array([half_spread_bps(a) for a in adv])) / 1e4
    imp = IMPACT_COEF * vol_d / adv  # $ cost = imp * trade^2

    # Variables in units of NAV (fractions) for numerical conditioning.
    s = cp.Variable(L, nonneg=True)  # sold from each lot
    b = cp.Variable(n, nonneg=True)  # bought of each security
    sold = lot_of @ s
    trade = sold + b
    w = w0 - sold + b
    lin_cost = lin @ trade
    cost = lin_cost + (imp * nav) @ cp.square(trade)
    tax = tax_per_dollar @ s * nav
    cash_lin = book.cash / nav + cp.sum(sold) - cp.sum(b) - lin_cost
    cash_floor = cash_lin - (imp * nav) @ cp.square(trade)
    BUF = 0.001  # stay a little inside limits so share rounding cannot tip a position over
    PEN = 50.0  # penalty per unit of NAV a soft limit is exceeded by
    slacks = []

    def soft(expr_le, limit):
        z = cp.Variable(nonneg=True)
        slacks.append(z)
        return expr_le <= limit + z

    cons = [s <= lots["value"].values / nav, w >= 0, cash_floor >= 0]
    for t in U:
        i = idx[t]
        etf = META[t]["asset_class"] == "etf"
        cap = m["max_etf_position_pct" if etf else "max_position_pct"] / 100 - BUF
        if t in restricted and restricted[t]["scope"] == "no_trade":
            cons += [b[i] == 0, sold[i] == 0]
            continue
        if t in restricted:
            cons.append(b[i] == 0)
        cons.append(soft(w[i], cap))
    sectors: dict[str, list[int]] = {}
    for t in U:
        sectors.setdefault(META[t]["sector"], []).append(idx[t])
    for sec, ids in sectors.items():
        frozen = sum(w0[i] for i in ids if U[i] in restricted and restricted[U[i]]["scope"] == "no_trade")
        if sec not in NON_EQUITY_SECTORS:
            cons.append(soft(cp.sum(w[ids]), max(m["max_sector_pct"] / 100 - BUF, frozen)))
    fi = sectors.get("Fixed Income", [])
    fi_expr = cp.sum(w[fi]) if fi else 0.0
    if m["min_fixed_income_pct"] > 0:
        cons.append(soft(-fi_expr, -(m["min_fixed_income_pct"] / 100 + BUF)))
    if fi:
        cons.append(soft(fi_expr, m["max_fixed_income_pct"] / 100 - BUF))
    if target_cash_pct is not None:
        cons += [soft(-cash_floor, -(target_cash_pct / 100 - 0.002)), soft(cash_lin, target_cash_pct / 100 + 0.002)]
    else:
        cons += [soft(-cash_floor, -(m["min_cash_pct"] / 100 + BUF)), soft(cash_lin, m["max_cash_pct"] / 100 - BUF)]
    if tax_budget is not None:
        cons.append(tax <= tax_budget)
    if max_turnover_pct is not None:
        cons.append(cp.sum(trade) <= max_turnover_pct / 100)
    Cp = cp.psd_wrap(C)
    if max_vol_pct is None and m.get("max_var99_pct"):
        # Translate the 1-day 99% VaR limit into a volatility budget, allowing for fat tails (x1.25).
        max_vol_pct = 100 * m["max_var99_pct"] / 100 / (2.326 * 1.3) * np.sqrt(252)
    if max_vol_pct is not None:
        vz = cp.Variable(nonneg=True)
        slacks.append(vz)
        Cs = R[U].cov().values * 252  # unshrunk sample covariance: the VaR check uses it too
        Cs = (Cs + Cs.T) / 2 + 1e-8 * np.eye(n)
        cons.append(cp.norm(np.linalg.cholesky(Cs).T @ w, 2) <= max_vol_pct / 100 + vz)
    penalty = PEN * cp.sum(cp.hstack(slacks)) if slacks else 0.0

    frictions = cost + tax_aversion * tax / nav
    cost_floor = 0.0005 * cp.sum(trade)  # small per-trade friction keeps the plan sparse
    if objective == "comply_min_change":
        obj = cp.quad_form(w - w0, Cp) + 0.05 * frictions
    elif objective == "min_risk":
        obj = cp.quad_form(w, Cp) + 0.5 * frictions
    elif objective == "track_benchmark":
        wb = np.zeros(n)
        if book.benchmark in idx:
            wb[idx[book.benchmark]] = 1.0
            obj = cp.quad_form(w - wb, Cp) + 0.5 * frictions
        else:
            wbf = pd.Series(0.0, index=Cfull.index)
            wbf[book.benchmark] = 1.0
            cov_ub = Cfull.loc[U, book.benchmark].values
            obj = cp.quad_form(w, Cp) - 2 * cov_ub @ w + 0.5 * frictions
    elif objective == "risk_parity":
        # Spinu's convex formulation scaled to the invested fraction; penalised distance to it.
        y = cp.Variable(n, nonneg=True)
        rp = cp.Problem(cp.Minimize(0.5 * cp.quad_form(y, Cp) - cp.sum(cp.log(y)) / n), [])
        rp.solve(solver=cp.CLARABEL)
        target = np.asarray(y.value) / np.sum(y.value) * (1 - m["min_cash_pct"] / 100 - 0.005)
        obj = cp.quad_form(w - target, Cp) + 10 * cp.sum_squares(w - target) + 0.2 * frictions
    else:
        raise ValueError(f"unknown objective {objective}")

    prob = cp.Problem(cp.Minimize(obj + penalty + cost_floor), cons)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        return Result(prob.status, pd.DataFrame(), pd.Series(dtype=float), pd.Series(dtype=float), book.cash, 0, 0, 0)

    sv = np.clip(np.asarray(s.value), 0, None) * nav
    sv[sv < 100] = 0.0  # ignore dust
    bv = np.clip(np.asarray(b.value), 0, None) * nav
    bv[bv < 100] = 0.0
    sells = lots.assign(sell_usd=sv)
    sells = sells[sells["sell_usd"] > 0].copy()
    sells["sell_shares"] = np.floor(sells["sell_usd"] / sells["price"])
    sells = sells[sells["sell_shares"] > 0]
    sells["sell_usd"] = sells["sell_shares"] * sells["price"]
    sells["tax"] = (
        sells["sell_usd"]
        * (sells["gain"] / sells["value"])
        * np.where(sells["term"] == "short", book.st_rate, book.lt_rate)
    )
    prices = pd.Series({t: market.last_price(t) for t in U})
    buys = pd.Series(bv, index=U)
    buys = (np.floor(buys / prices) * prices)[lambda x: x > 0]
    sold_by = sells.groupby("ticker")["sell_usd"].sum()
    newv = pd.Series(v0, index=U).sub(sold_by.reindex(U).fillna(0)).add(buys.reindex(U).fillna(0))
    tr = sold_by.reindex(U).fillna(0) + buys.reindex(U).fillna(0)
    est_cost = float((lin * tr.values).sum() + (imp * tr.values**2).sum())
    new_cash = book.cash + sold_by.sum() - buys.sum() - est_cost
    return Result(
        prob.status, sells, buys, newv[newv > 1], float(new_cash), float(sells["tax"].sum()), est_cost, float(tr.sum())
    )


def frontier(
    book: Book, market: Market, restricted: dict[str, dict], candidates: list[str], budgets: list[float | None]
) -> list[dict]:
    from .risk import analyze

    out = []
    for tb in budgets:
        r = rebalance(book, market, restricted, "min_risk", candidates, tax_budget=tb)
        if not r.new_values.size:
            out.append({"tax_budget": tb, "status": r.status})
            continue
        w = r.new_values / book.nav
        a = analyze(market, w, book.nav, book.benchmark, values=r.new_values)
        top = w.sort_values(ascending=False)
        out.append(
            {
                "tax_budget": tb,
                "tax_paid": round(r.est_tax),
                "trading_cost": round(r.est_cost),
                "turnover_usd": round(r.turnover),
                "volatility_pct": a["volatility_annual_pct"],
                "var99_pct": a["var"]["var99"]["historical"]["pct"],
                "largest_position": f"{top.index[0]} {100 * top.iloc[0]:.1f}%",
                "positions": int((w > 0.001).sum()),
            }
        )
    return out
