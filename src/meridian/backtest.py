"""Walk-forward backtests of portfolio construction rules on the stock universe.

Each rebalance date uses only data available before it (no look-ahead). Costs are charged on
turnover. Survivorship bias is present (today's large caps), and the report says so.
"""

from __future__ import annotations

from collections.abc import Callable

import cvxpy as cp
import numpy as np
import pandas as pd

from .market import META, Market

STRATEGIES = {
    "equal_weight": "Equal weight across the universe",
    "inverse_vol": "Weights proportional to 1 / 63-day volatility",
    "min_variance": "Long-only minimum variance (1-year shrunk covariance, 10% cap)",
    "risk_parity": "Equal risk contribution (1-year covariance)",
    "momentum": "Top 10 by 12-1 month momentum, equal weight",
    "sixty_forty": "60% SPY / 40% IEF",
    "spy": "Buy and hold SPY",
}


def _w_equal(R: pd.DataFrame) -> pd.Series:
    return pd.Series(1 / R.shape[1], index=R.columns)


def _w_invvol(R: pd.DataFrame) -> pd.Series:
    iv = 1 / R.tail(63).std()
    return iv / iv.sum()


def _cov(R: pd.DataFrame) -> np.ndarray:
    C = R.tail(252).cov().values * 252
    C = 0.8 * C + 0.2 * np.diag(np.diag(C))
    return (C + C.T) / 2


def _w_minvar(R: pd.DataFrame) -> pd.Series:
    C = _cov(R)
    w = cp.Variable(len(C))
    cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(C))), [cp.sum(w) == 1, w >= 0, w <= 0.10]).solve(
        solver=cp.CLARABEL
    )
    x = np.clip(w.value, 0, None)
    return pd.Series(x / x.sum(), index=R.columns)


def _w_rp(R: pd.DataFrame) -> pd.Series:
    C = _cov(R)
    y = cp.Variable(len(C), nonneg=True)
    cp.Problem(cp.Minimize(0.5 * cp.quad_form(y, cp.psd_wrap(C)) - cp.sum(cp.log(y)) / len(C))).solve(
        solver=cp.CLARABEL
    )
    x = np.asarray(y.value)
    return pd.Series(x / x.sum(), index=R.columns)


def _w_mom(R: pd.DataFrame, px: pd.DataFrame) -> pd.Series:
    p = px.loc[: R.index[-1], list(R.columns)]
    score = p.iloc[-21] / p.iloc[-252] - 1
    top = score.dropna().sort_values(ascending=False).head(10).index
    return pd.Series(1 / len(top), index=top).reindex(R.columns).fillna(0.0)


def run(
    market: Market,
    strategy: str,
    start: str = "2016-01-01",
    end: str | None = None,
    cost_bps: float = 10.0,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy. Choose from: {', '.join(STRATEGIES)}")
    stocks = [t for t in market.prices.columns if META[t]["asset_class"] == "equity"]
    rets = market.returns
    end_ts = pd.Timestamp(end) if end else rets.index[-1]
    period = rets.loc[start:end_ts]
    month_ends = period.groupby(period.index.to_period("M")).tail(1).index
    rf = market.factors["RF"].reindex(period.index).fillna(0.0) if not market.factors.empty else 0.0 * period.iloc[:, 0]

    w_prev = pd.Series(dtype=float)
    daily = []
    turnover_total = 0.0
    weights_log = []
    rebal_dates = list(month_ends)
    for k, d in enumerate(rebal_dates):
        hist = rets.loc[:d]
        if strategy in ("sixty_forty", "spy"):
            w = pd.Series({"SPY": 0.6, "IEF": 0.4}) if strategy == "sixty_forty" else pd.Series({"SPY": 1.0})
        else:
            R = hist[stocks].tail(260).dropna(axis=1)
            w = {
                "equal_weight": _w_equal,
                "inverse_vol": _w_invvol,
                "min_variance": _w_minvar,
                "risk_parity": _w_rp,
            }.get(strategy, lambda r: _w_mom(r, market.prices))(R)
        w = w[w > 1e-6]
        w = w / w.sum()
        turn = float(w.subtract(w_prev, fill_value=0).abs().sum()) if len(w_prev) else 1.0
        if strategy == "spy" and len(w_prev):
            turn = 0.0
        turnover_total += turn
        nxt = rebal_dates[k + 1] if k + 1 < len(rebal_dates) else end_ts
        seg = rets.loc[d:nxt].iloc[1:][list(w.index)].fillna(0.0)
        if seg.empty:
            break
        # weights drift within the month
        growth = (1 + seg).cumprod()
        val = growth.mul(w, axis=1)
        port = val.sum(axis=1)
        r = port.pct_change().fillna(port.iloc[0] - 1)
        r.iloc[0] -= turn * cost_bps / 1e4
        daily.append(r)
        w_prev = val.iloc[-1] / val.iloc[-1].sum()
        weights_log.append(
            {
                "date": str(d.date()),
                "top": {t: round(100 * x, 1) for t, x in w.sort_values(ascending=False).head(5).items()},
            }
        )
        if progress and (k + 1) % 12 == 0:
            progress(k + 1, len(rebal_dates))
    r = pd.concat(daily)
    r = r[~r.index.duplicated()]
    ex = r - rf.reindex(r.index).fillna(0.0)
    wealth = (1 + r).cumprod()
    years = len(r) / 252
    cagr = wealth.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(252)
    dn = r[r < 0].std() * np.sqrt(252)
    dd = wealth / wealth.cummax() - 1
    monthly = (1 + r).resample("ME").prod() - 1
    yearly = (1 + r).resample("YE").prod() - 1
    curve = wealth.resample("ME").last()
    return {
        "strategy": strategy,
        "description": STRATEGIES[strategy],
        "period": f"{r.index[0].date()} to {r.index[-1].date()}",
        "rebalance": "monthly",
        "cost_bps_per_turnover": cost_bps,
        "cagr_pct": round(100 * cagr, 2),
        "volatility_pct": round(100 * vol, 2),
        "sharpe": round(float(ex.mean() / ex.std() * np.sqrt(252)), 2),
        "sortino": round(float(ex.mean() * 252 / dn), 2) if dn else None,
        "max_drawdown_pct": round(100 * float(dd.min()), 2),
        "max_drawdown_trough": str(dd.idxmin().date()),
        "calmar": round(float(cagr / -dd.min()), 2) if dd.min() < 0 else None,
        "worst_month_pct": round(100 * float(monthly.min()), 2),
        "best_month_pct": round(100 * float(monthly.max()), 2),
        "pct_positive_months": round(100 * float((monthly > 0).mean()), 1),
        "annual_turnover_pct": round(100 * turnover_total / years, 1),
        "calendar_year_returns_pct": {str(i.year): round(100 * v, 1) for i, v in yearly.items()},
        "growth_of_100": {str(i.date()): round(100 * v, 1) for i, v in curve.items()},
        "last_weights": weights_log[-1] if weights_log else None,
        "caveats": [
            "Universe is today's large caps: survivorship bias flatters stock strategies.",
            "Past performance does not predict future returns. Research output, not a recommendation.",
        ],
    }
