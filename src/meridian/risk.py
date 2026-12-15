"""Portfolio risk: volatility, VaR/CVaR (four methods), risk decomposition, drawdown, liquidity,
concentration, VaR model backtesting (Kupiec POF + Basel traffic light), and factor exposure."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .market import META, Market

TRADING_DAYS = 252
EWMA_LAMBDA = 0.94


def window(market: Market, tickers: list[str], lookback: int = 504) -> pd.DataFrame:
    r = market.returns[tickers].tail(lookback)
    return r.dropna(how="any")


def covariance(R: pd.DataFrame, method: str = "sample") -> pd.DataFrame:
    """Annualised covariance. 'ewma' follows RiskMetrics (lambda 0.94)."""
    if method == "ewma":
        x = R.values - R.values.mean(axis=0)
        n = len(x)
        wts = (1 - EWMA_LAMBDA) * EWMA_LAMBDA ** np.arange(n - 1, -1, -1)
        wts /= wts.sum()
        c = (x * wts[:, None]).T @ x
        return pd.DataFrame(c * TRADING_DAYS, index=R.columns, columns=R.columns)
    return R.cov() * TRADING_DAYS


def var_block(pr: np.ndarray, nav: float, ewma_vol_d: float) -> dict:
    """1-day VaR and expected shortfall at 95/99% by four methods, in % of NAV and USD."""
    out = {}
    mu, sd = pr.mean(), pr.std(ddof=1)
    skew, kurt = stats.skew(pr), stats.kurtosis(pr)
    for cl in (0.95, 0.99):
        q = 1 - cl
        hist = -np.quantile(pr, q)
        es = -pr[pr <= np.quantile(pr, q)].mean()
        z = stats.norm.ppf(q)
        para = -(mu + z * sd)
        zcf = z + (z**2 - 1) * skew / 6 + (z**3 - 3 * z) * kurt / 24 - (2 * z**3 - 5 * z) * skew**2 / 36
        cf = -(mu + zcf * sd)
        ew = -(z * ewma_vol_d)
        k = int(cl * 100)
        out[f"var{k}"] = {
            m: {"pct": round(100 * v, 3), "usd": round(v * nav)}
            for m, v in (("historical", hist), ("parametric_normal", para), ("cornish_fisher", cf), ("ewma", ew))
        }
        out[f"es{k}"] = {"pct": round(100 * es, 3), "usd": round(es * nav)}
    out["ten_day_var99_historical_usd"] = round(-np.quantile(pr, 0.01) * np.sqrt(10) * nav)
    out["return_skew"] = round(float(skew), 3)
    out["excess_kurtosis"] = round(float(kurt), 3)
    return out


def risk_contributions(w: pd.Series, cov: pd.DataFrame) -> pd.DataFrame:
    w = w.reindex(cov.index).fillna(0.0)
    sig = float(np.sqrt(w @ cov @ w))
    mrc = cov @ w / sig
    crc = w * mrc
    return pd.DataFrame(
        {"weight": w, "vol": np.sqrt(np.diag(cov)), "marginal": mrc, "contribution": crc, "pct_of_risk": crc / sig}
    )


def drawdown(series: pd.Series) -> dict:
    wealth = (1 + series).cumprod()
    peak = wealth.cummax()
    dd = wealth / peak - 1
    trough = dd.idxmin()
    start = wealth.loc[:trough].idxmax()
    rec = wealth.loc[trough:]
    recovered = rec[rec >= wealth.loc[start]]
    return {
        "max_drawdown_pct": round(100 * float(dd.min()), 2),
        "peak": str(start.date()),
        "trough": str(trough.date()),
        "recovered": str(recovered.index[0].date()) if len(recovered) else None,
        "current_drawdown_pct": round(100 * float(dd.iloc[-1]), 2),
    }


def kupiec(breaches: int, n: int, p: float = 0.01) -> float:
    """p-value of Kupiec's proportion-of-failures test."""
    if n == 0:
        return 1.0
    x = breaches
    phat = x / n
    if x == 0:
        lr = -2 * n * np.log(1 - p)
    elif x == n:
        lr = -2 * n * np.log(p)
    else:
        lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - phat) - x * np.log(phat))
    return float(1 - stats.chi2.cdf(lr, 1))


def var_backtest(market: Market, w: pd.Series, window_days: int = 250, test_days: int = 500) -> dict:
    """Roll a 99% 1-day historical VaR with today's weights and count exceptions (Basel style)."""
    R = market.returns[list(w.index)].dropna().tail(window_days + test_days)
    pr = (R @ w).values
    breaches, rows = 0, []
    for i in range(window_days, len(pr)):
        v = -np.quantile(pr[i - window_days : i], 0.01)
        if -pr[i] > v:
            breaches += 1
            rows.append(
                {"date": str(R.index[i].date()), "loss_pct": round(-100 * pr[i], 2), "var_pct": round(100 * v, 2)}
            )
    n = len(pr) - window_days
    per250 = breaches * 250 / n if n else 0
    zone = "green" if per250 <= 4 else "yellow" if per250 <= 9 else "red"
    return {
        "test_days": n,
        "expected_exceptions": round(0.01 * n, 1),
        "exceptions": breaches,
        "kupiec_p_value": round(kupiec(breaches, n), 4),
        "basel_zone": zone,
        "model_ok": kupiec(breaches, n) > 0.05,
        "worst_exceptions": sorted(rows, key=lambda r: -r["loss_pct"])[:5],
    }


def liquidity(market: Market, values: pd.Series, participation: float) -> dict:
    rows = []
    for t, v in values.items():
        adv = market.adv_usd(t)
        days = v / (adv * participation) if adv else float("inf")
        rows.append({"ticker": t, "position_usd": round(v), "adv_usd": round(adv), "days_to_exit": round(days, 2)})
    rows.sort(key=lambda r: -r["days_to_exit"])
    total = values.sum()
    one_day = sum(min(v, market.adv_usd(t) * participation) for t, v in values.items())
    return {
        "participation_cap": participation,
        "pct_liquidatable_1d": round(100 * one_day / total, 1) if total else 0,
        "slowest": rows[:5],
    }


def correlation_hotspots(R: pd.DataFrame, w: pd.Series, threshold: float = 0.75) -> list[dict]:
    c = R.corr()
    out = []
    cols = list(c.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            if c.at[a, b] >= threshold:
                out.append(
                    {
                        "pair": f"{a}/{b}",
                        "correlation": round(float(c.at[a, b]), 2),
                        "combined_weight_pct": round(100 * (w.get(a, 0) + w.get(b, 0)), 1),
                    }
                )
    return sorted(out, key=lambda r: -r["combined_weight_pct"])[:8]


def factor_exposure(market: Market, pr: pd.Series) -> dict:
    """OLS of daily portfolio excess returns on Fama-French 5 factors + momentum."""
    f = market.factors
    if f.empty:
        return {"available": False}
    df = pd.concat([pr.rename("p"), f], axis=1, join="inner").dropna()
    if len(df) < 120:
        return {"available": False, "reason": "not enough overlapping factor history"}
    names = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]
    y = df["p"] - df["RF"]
    X = np.column_stack([np.ones(len(df)), df[names].values])
    beta, *_ = np.linalg.lstsq(X, y.values, rcond=None)
    resid = y.values - X @ beta
    dof = len(y) - X.shape[1]
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    fcov = df[names].cov().values * TRADING_DAYS
    b = beta[1:]
    sys_var = float(b @ fcov @ b)
    idio_var = float(s2 * TRADING_DAYS)
    labels = {
        "Mkt-RF": "market",
        "SMB": "size (small minus big)",
        "HML": "value (high minus low B/M)",
        "RMW": "profitability",
        "CMA": "investment (conservative minus aggressive)",
        "MOM": "momentum",
    }
    return {
        "available": True,
        "observations": int(len(df)),
        "sample": f"{df.index[0].date()} to {df.index[-1].date()}",
        "alpha_annual_pct": round(100 * beta[0] * TRADING_DAYS, 2),
        "alpha_t_stat": round(beta[0] / se[0], 2),
        "betas": {
            n: {"beta": round(float(v), 3), "t_stat": round(float(v / s), 1), "meaning": labels[n]}
            for n, v, s in zip(names, b, se[1:], strict=True)
        },
        "r_squared": round(float(r2), 3),
        "systematic_risk_pct": round(100 * sys_var / (sys_var + idio_var), 1),
        "idiosyncratic_vol_pct": round(100 * np.sqrt(idio_var), 2),
    }


def analyze(
    market: Market,
    w: pd.Series,
    nav: float,
    benchmark: str,
    lookback: int = 504,
    cov_method: str = "sample",
    participation: float = 0.10,
    values: pd.Series | None = None,
) -> dict:
    tickers = list(w.index)
    R = window(market, sorted(set(tickers + [benchmark])), lookback)
    pr = R[tickers] @ w
    C = covariance(R, cov_method)
    Ch = C.loc[tickers, tickers]
    sig = float(np.sqrt(w @ Ch @ w))
    ewma_d = float(np.sqrt(w @ covariance(R[tickers], "ewma") @ w / TRADING_DAYS))
    rc = risk_contributions(w, Ch)
    wb = pd.Series(0.0, index=C.index)
    wb[benchmark] = 1.0
    wp = w.reindex(C.index).fillna(0.0)
    te = float(np.sqrt((wp - wb) @ C @ (wp - wb)))
    beta = float(np.cov(pr, R[benchmark])[0, 1] / R[benchmark].var())
    sectors = rc.groupby([META[t]["sector"] for t in rc.index])[["weight", "pct_of_risk"]].sum()
    top = rc.sort_values("contribution", ascending=False)
    div_ratio = float((w * np.sqrt(np.diag(Ch))).sum() / sig) if sig > 0 else 0.0
    return {
        "lookback_days": len(R),
        "window": f"{R.index[0].date()} to {R.index[-1].date()}",
        "covariance": cov_method,
        "volatility_annual_pct": round(100 * sig, 2),
        "ewma_volatility_annual_pct": round(100 * ewma_d * np.sqrt(TRADING_DAYS), 2),
        "beta_vs_benchmark": round(beta, 3),
        "benchmark": benchmark,
        "tracking_error_pct": round(100 * te, 2),
        "var": var_block(pr.values, nav, ewma_d),
        "drawdown_current_weights": drawdown(pr),
        "diversification_ratio": round(div_ratio, 2),
        "effective_number_of_positions": round(float(1 / (w / w.sum()).pow(2).sum()), 1),
        "top_risk_contributors": [
            {
                "ticker": t,
                "weight_pct": round(100 * r.weight, 2),
                "pct_of_risk": round(100 * r.pct_of_risk, 1),
                "risk_to_weight": round(r.pct_of_risk / r.weight * w.sum(), 2) if r.weight else None,
            }
            for t, r in top.head(8).iterrows()
        ],
        "sector_risk": [
            {"sector": s, "weight_pct": round(100 * r.weight, 1), "pct_of_risk": round(100 * r.pct_of_risk, 1)}
            for s, r in sectors.sort_values("pct_of_risk", ascending=False).iterrows()
        ],
        "correlation_hotspots": correlation_hotspots(R[tickers], w),
        "liquidity": liquidity(market, values if values is not None else w * nav, participation),
        "factors": factor_exposure(market, pr),
        "_returns": pr,
        "_cov": Ch,
    }
