"""Portfolio state: positions, weights, lots and unrealised gains, valued at the latest close."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import db
from .market import META, Market

LT_DAYS = 365


@dataclass
class Book:
    id: str
    name: str
    client: str
    mandate: dict
    benchmark: str
    cash: float
    st_rate: float
    lt_rate: float
    lots: pd.DataFrame  # one row per tax lot, with market value and gain
    as_of: pd.Timestamp

    @property
    def shares(self) -> pd.Series:
        return self.lots.groupby("ticker")["shares"].sum()

    @property
    def values(self) -> pd.Series:
        return self.lots.groupby("ticker")["value"].sum().sort_values(ascending=False)

    @property
    def nav(self) -> float:
        return float(self.values.sum() + self.cash)

    @property
    def weights(self) -> pd.Series:
        """Security weights as a share of NAV (cash excluded)."""
        return self.values / self.nav

    def sector_weights(self) -> pd.Series:
        w = self.weights
        return w.groupby([META[t]["sector"] for t in w.index]).sum().sort_values(ascending=False)

    def fixed_income_weight(self) -> float:
        return float(sum(w for t, w in self.weights.items() if META[t]["sector"] == "Fixed Income"))

    def summary_rows(self) -> list[dict]:
        g = self.lots.groupby("ticker").agg(
            shares=("shares", "sum"),
            value=("value", "sum"),
            cost=("cost", "sum"),
            gain_st=("gain_st", "sum"),
            gain_lt=("gain_lt", "sum"),
            first_bought=("acquired", "min"),
            lots=("id", "count"),
        )
        rows = []
        for t, r in g.sort_values("value", ascending=False).iterrows():
            rows.append(
                {
                    "ticker": t,
                    "name": META[t]["name"],
                    "sector": META[t]["sector"],
                    "shares": round(r["shares"], 2),
                    "price": round(r["value"] / r["shares"], 2),
                    "market_value": round(r["value"]),
                    "weight_pct": round(100 * r["value"] / self.nav, 2),
                    "unrealized_gain": round(r["value"] - r["cost"]),
                    "unrealized_gain_pct": round(100 * (r["value"] / r["cost"] - 1), 1) if r["cost"] else None,
                    "short_term_gain": round(r["gain_st"]),
                    "long_term_gain": round(r["gain_lt"]),
                    "tax_lots": int(r["lots"]),
                    "first_bought": r["first_bought"],
                }
            )
        return rows

    def embedded_tax(self) -> float:
        """Tax due if every position were sold today (gains only; losses offset within the book)."""
        st = self.lots["gain_st"].sum()
        lt = self.lots["gain_lt"].sum()
        return max(0.0, st * self.st_rate + lt * self.lt_rate)


def load_book(conn: sqlite3.Connection, pid: str, market: Market) -> Book:
    p = db.portfolio_row(conn, pid)
    lots = db.lots_frame(conn, pid)
    as_of = market.last_date()
    px = {t: market.last_price(t) for t in lots["ticker"].unique()}
    lots["price"] = lots["ticker"].map(px)
    lots["value"] = lots["shares"] * lots["price"]
    lots["cost"] = lots["shares"] * lots["cost_per_share"]
    lots["gain"] = lots["value"] - lots["cost"]
    held = (as_of - pd.to_datetime(lots["acquired"])).dt.days
    lots["term"] = np.where(held >= LT_DAYS, "long", "short")
    lots["gain_st"] = np.where(lots["term"] == "short", lots["gain"], 0.0)
    lots["gain_lt"] = np.where(lots["term"] == "long", lots["gain"], 0.0)
    return Book(
        pid,
        p["name"],
        p["client"],
        db.mandate(conn, p["mandate_id"]),
        p["benchmark"],
        float(p["cash"]),
        float(p["st_tax_rate"]),
        float(p["lt_tax_rate"]),
        lots,
        as_of,
    )
