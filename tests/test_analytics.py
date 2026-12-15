import numpy as np
import pandas as pd
import pytest

from meridian import db
from meridian.backtest import run
from meridian.book import load_book
from meridian.compliance import check_holdings
from meridian.optimize import frontier, rebalance
from meridian.risk import analyze, kupiec, risk_contributions, var_backtest
from meridian.stress import HISTORICAL, historical, hypothetical


def test_market_cache_is_complete(market):
    assert market.prices.shape[1] == 47
    assert market.prices.index[0].year == 2014
    assert {"Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "MOM"} <= set(market.factors.columns)
    for _, (_, d0, d1, _) in HISTORICAL.items():
        assert market.prices.loc[d0:d1].shape[0] >= 1


def test_seeded_books_value_to_their_nav(conn, market):
    for pid, nav in [("GROWTH-01", 50e6), ("BAL-02", 20e6), ("FDR-03", 12e6)]:
        b = load_book(conn, pid, market)
        assert abs(b.nav - nav) / nav < 1e-4


def test_risk_contributions_sum_to_volatility(conn, market):
    b = load_book(conn, "GROWTH-01", market)
    a = analyze(market, b.weights, b.nav, b.benchmark)
    rc = risk_contributions(b.weights, a["_cov"])
    assert rc["contribution"].sum() == pytest.approx(a["volatility_annual_pct"] / 100, abs=6e-4)
    assert rc["pct_of_risk"].sum() == pytest.approx(1.0)


def test_concentrated_position_dominates_risk(conn, market):
    b = load_book(conn, "FDR-03", market)
    a = analyze(market, b.weights, b.nav, b.benchmark)
    top = a["top_risk_contributors"][0]
    assert top["ticker"] == "NVDA" and top["pct_of_risk"] > top["weight_pct"]
    assert a["var"]["es99"]["pct"] >= a["var"]["var99"]["historical"]["pct"]


def test_kupiec():
    assert kupiec(5, 500) > 0.9  # exactly as expected
    assert kupiec(20, 500) < 0.001  # far too many exceptions


def test_var_backtest_runs(conn, market):
    b = load_book(conn, "BAL-02", market)
    v = var_backtest(market, b.weights)
    assert v["test_days"] == 500 and v["basel_zone"] in {"green", "yellow", "red"}


def test_stress_replay_matches_hand_calculation(conn, market):
    b = load_book(conn, "FDR-03", market)
    covid = next(s for s in historical(market, b.values, b.nav, b.benchmark) if s["scenario"] == "covid_crash")
    px = market.prices
    manual = sum(
        v * (px[t].loc[:"2020-03-23"].iloc[-1] / px[t].loc[:"2020-02-19"].iloc[-1] - 1) for t, v in b.values.items()
    )
    assert covid["pnl_usd"] == round(manual)
    assert covid["benchmark_return_pct"] < -30


def test_bonds_hedge_an_equity_shock(conn, market):
    b = load_book(conn, "BAL-02", market)
    eq = hypothetical(market, b.values, b.nav, {"SPY": -0.20}, "x")
    g = load_book(conn, "GROWTH-01", market)
    eq_g = hypothetical(market, g.values, g.nav, {"SPY": -0.20}, "x")
    assert eq_g["pnl_pct_nav"] < eq["pnl_pct_nav"] < 0


def test_compliance_flags_seeded_breaches(conn, market):
    b = load_book(conn, "GROWTH-01", market)
    rules = {
        (r["rule"], r["status"]) for r in check_holdings(b.weights, b.cash / b.nav, b.mandate, db.restricted(conn))
    }
    assert ("max_position", "fail") in rules and ("max_sector", "fail") in rules
    assert ("restricted_holding", "warn") in rules


def test_rebalance_cures_breaches_without_touching_frozen_name(conn, market):
    b = load_book(conn, "GROWTH-01", market)
    rs = db.restricted(conn)
    r = rebalance(b, market, rs, "comply_min_change")
    assert r.status == "optimal"
    w = r.new_values / b.nav
    after = check_holdings(w, r.new_cash / b.nav, b.mandate, rs)
    assert all(x["status"] != "fail" for x in after)
    assert "GS" not in set(r.sells["ticker"]) and "GS" not in r.buys.index
    assert w["GS"] == pytest.approx(b.weights["GS"])


def test_tax_budget_binds_and_selects_cheapest_lots(conn, market):
    b = load_book(conn, "FDR-03", market)
    rs = db.restricted(conn)
    r = rebalance(b, market, rs, "min_risk", ["SPY", "IEF", "GLD"], tax_budget=250_000)
    assert r.est_tax <= 250_000 * 1.001
    nv = b.lots[b.lots.ticker == "NVDA"]
    sold = r.sells[r.sells.ticker == "NVDA"]
    if len(sold) and len(nv) > 1:
        # the highest-basis NVDA lot is used before any lower-basis one
        assert sold["cost_per_share"].max() == pytest.approx(nv["cost_per_share"].max())


def test_frontier_is_monotone(conn, market):
    b = load_book(conn, "FDR-03", market)
    rows = frontier(b, market, db.restricted(conn), ["SPY", "IEF", "GLD"], [0, 200_000, 600_000])
    vols = [r["volatility_pct"] for r in rows]
    assert vols[0] >= vols[1] >= vols[2]
    assert rows[0]["tax_paid"] <= 1


def test_backtest_no_lookahead_and_sane(market):
    r = run(market, "spy", "2016-01-01")
    spy = market.prices["SPY"]
    expected = spy.loc[: r["period"][-10:]].iloc[-1] / spy.loc[:"2016-01-29"].iloc[-1]
    final = list(r["growth_of_100"].values())[-1] / 100
    assert final == pytest.approx(expected, rel=0.02)
    eq = run(market, "equal_weight", "2020-01-01")
    assert -60 < eq["max_drawdown_pct"] < 0 and eq["annual_turnover_pct"] > 0


def test_returns_frame_has_no_infinities(market):
    assert np.isfinite(market.returns.fillna(0).values).all()
    assert isinstance(market.returns.index, pd.DatetimeIndex)
