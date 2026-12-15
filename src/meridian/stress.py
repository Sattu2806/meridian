"""Stress testing: replay real historical crises on today's holdings, and beta-mapped hypothetical shocks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .market import META, Market

HISTORICAL = {
    "aug2015_china_deval": (
        "Aug 2015 China devaluation",
        "2015-08-17",
        "2015-08-25",
        "Yuan devaluation, global growth scare, flash crash at the US open.",
    ),
    "q4_2018_selloff": (
        "Q4 2018 Fed tightening selloff",
        "2018-09-20",
        "2018-12-24",
        "Rate-hike and quantitative-tightening fears; S&P 500 fell almost 20%.",
    ),
    "covid_crash": (
        "COVID-19 crash",
        "2020-02-19",
        "2020-03-23",
        "Fastest bear market on record: -34% in 23 trading days.",
    ),
    "rate_shock_2022": (
        "2022 inflation & rate shock",
        "2022-01-03",
        "2022-10-12",
        "Fed hiked 300bp+; stocks and long bonds fell together, so 60/40 failed.",
    ),
    "svb_2023": (
        "March 2023 regional bank crisis",
        "2023-03-08",
        "2023-03-17",
        "Silicon Valley Bank failure; financials hit, Treasuries rallied.",
    ),
    "yen_carry_2024": (
        "Aug 2024 yen carry-trade unwind",
        "2024-07-16",
        "2024-08-05",
        "BoJ hike unwound leveraged positions; Nasdaq -13%, VIX spiked above 60 intraday.",
    ),
    "deepseek_2025": (
        "DeepSeek AI shock",
        "2025-01-24",
        "2025-01-27",
        "Cheap Chinese AI model questioned AI capex; NVIDIA lost ~17% in one day.",
    ),
    "tariff_2025": (
        "April 2025 tariff shock",
        "2025-04-02",
        "2025-04-08",
        "Broad US tariff announcement; S&P 500 fell ~12% in four sessions.",
    ),
}

HYPOTHETICAL_DRIVERS = {
    "equity_market": ("SPY", "US equity market"),
    "tech": ("QQQ", "Nasdaq-100 / growth tech"),
    "small_caps": ("IWM", "US small caps"),
    "long_rates": ("TLT", "Long Treasury price (negative = rates up)"),
    "credit": ("LQD", "Investment-grade credit"),
    "gold": ("GLD", "Gold"),
    "oil": ("USO", "Crude oil"),
}

PRESETS = {
    "market_down_20": ("Equity market -20%", {"SPY": -0.20}),
    "tech_down_30": ("Tech/AI unwind: Nasdaq-100 -30%", {"QQQ": -0.30}),
    "rates_up_100bp": ("Rates +100bp (long Treasuries ~ -16%)", {"TLT": -0.16}),
    "oil_spike": ("Oil supply shock +50%", {"USO": 0.50}),
    "stagflation": ("Stagflation: equities -15%, long bonds -10%, oil +40%", {"SPY": -0.15, "TLT": -0.10, "USO": 0.40}),
}


def _window_return(market: Market, t: str, d0: str, d1: str) -> float | None:
    s = market.prices[t].loc[:d1].dropna()
    start = market.prices[t].loc[:d0].dropna()
    if start.empty or s.empty or s.index[-1] < pd.Timestamp(d0):
        return None
    return float(s.iloc[-1] / start.iloc[-1] - 1)


def historical(
    market: Market, values: pd.Series, nav: float, benchmark: str, keys: list[str] | None = None
) -> list[dict]:
    out = []
    for k in keys or list(HISTORICAL):
        name, d0, d1, desc = HISTORICAL[k]
        rets = {t: _window_return(market, t, d0, d1) for t in values.index}
        pnl = {t: v * rets[t] for t, v in values.items() if rets[t] is not None}
        total = sum(pnl.values())
        worst = sorted(pnl.items(), key=lambda kv: kv[1])[:3]
        sec: dict[str, float] = {}
        for t, x in pnl.items():
            sec[META[t]["sector"]] = sec.get(META[t]["sector"], 0) + x
        bench = _window_return(market, benchmark, d0, d1)
        out.append(
            {
                "scenario": k,
                "name": name,
                "window": f"{d0} to {d1}",
                "what_happened": desc,
                "pnl_usd": round(total),
                "pnl_pct_nav": round(100 * total / nav, 2),
                "benchmark_return_pct": round(100 * bench, 2) if bench is not None else None,
                "worst_positions": [
                    {"ticker": t, "pnl_usd": round(x), "move_pct": round(100 * rets[t], 1)} for t, x in worst
                ],
                "worst_sector": min(sec, key=sec.get) if sec else None,
            }
        )
    return sorted(out, key=lambda r: r["pnl_usd"])


def driver_betas(market: Market, tickers: list[str], drivers: list[str], lookback: int = 504) -> pd.DataFrame:
    """Multivariate OLS beta of each security on the shock drivers (weekly returns, to soften noise)."""
    px = market.prices[sorted(set(tickers) | set(drivers))].tail(lookback + 5)
    wk = px.resample("W-FRI").last().pct_change(fill_method=None).dropna()
    X = np.column_stack([np.ones(len(wk)), wk[drivers].values])
    out = {}
    for t in tickers:
        if t in drivers and len(drivers) == 1:
            out[t] = [1.0]
            continue
        b, *_ = np.linalg.lstsq(X, wk[t].values, rcond=None)
        out[t] = list(b[1:])
    return pd.DataFrame(out, index=drivers).T


def hypothetical(market: Market, values: pd.Series, nav: float, shocks: dict[str, float], label: str) -> dict:
    drivers = list(shocks)
    B = driver_betas(market, list(values.index), drivers)
    move = B @ pd.Series(shocks)
    pnl = values * move.reindex(values.index)
    rows = sorted(
        (
            {
                "ticker": t,
                "position_usd": round(values[t]),
                "expected_move_pct": round(100 * move[t], 1),
                "pnl_usd": round(pnl[t]),
            }
            for t in values.index
        ),
        key=lambda r: r["pnl_usd"],
    )
    return {
        "scenario": label,
        "shocks": {k: f"{100 * v:+.0f}%" for k, v in shocks.items()},
        "pnl_usd": round(float(pnl.sum())),
        "pnl_pct_nav": round(100 * float(pnl.sum()) / nav, 2),
        "method": "Weekly-return betas to each driver over ~2 years; linear (no convexity).",
        "worst_positions": rows[:5],
        "best_positions": rows[-3:][::-1],
    }
