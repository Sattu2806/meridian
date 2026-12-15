"""Market data: a fixed research universe, daily prices and Fama-French factors.

Prices come from Yahoo's public chart endpoint (adjusted close + volume); factors come from
Kenneth French's data library. Both are cached as CSV under data/market so the server runs
offline; `refresh()` updates the cache.
"""

from __future__ import annotations

import io
import json
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import settings

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) meridian-research/1.0"

# ticker, name, sector, asset class
UNIVERSE: list[tuple[str, str, str, str]] = [
    ("AAPL", "Apple", "Information Technology", "equity"),
    ("MSFT", "Microsoft", "Information Technology", "equity"),
    ("NVDA", "NVIDIA", "Information Technology", "equity"),
    ("AVGO", "Broadcom", "Information Technology", "equity"),
    ("AMD", "Advanced Micro Devices", "Information Technology", "equity"),
    ("ORCL", "Oracle", "Information Technology", "equity"),
    ("CRM", "Salesforce", "Information Technology", "equity"),
    ("INTC", "Intel", "Information Technology", "equity"),
    ("GOOGL", "Alphabet", "Communication Services", "equity"),
    ("META", "Meta Platforms", "Communication Services", "equity"),
    ("NFLX", "Netflix", "Communication Services", "equity"),
    ("DIS", "Walt Disney", "Communication Services", "equity"),
    ("AMZN", "Amazon", "Consumer Discretionary", "equity"),
    ("TSLA", "Tesla", "Consumer Discretionary", "equity"),
    ("HD", "Home Depot", "Consumer Discretionary", "equity"),
    ("MCD", "McDonald's", "Consumer Discretionary", "equity"),
    ("JPM", "JPMorgan Chase", "Financials", "equity"),
    ("BAC", "Bank of America", "Financials", "equity"),
    ("GS", "Goldman Sachs", "Financials", "equity"),
    ("V", "Visa", "Financials", "equity"),
    ("BRK-B", "Berkshire Hathaway", "Financials", "equity"),
    ("UNH", "UnitedHealth", "Health Care", "equity"),
    ("JNJ", "Johnson & Johnson", "Health Care", "equity"),
    ("LLY", "Eli Lilly", "Health Care", "equity"),
    ("PFE", "Pfizer", "Health Care", "equity"),
    ("MRK", "Merck", "Health Care", "equity"),
    ("PG", "Procter & Gamble", "Consumer Staples", "equity"),
    ("KO", "Coca-Cola", "Consumer Staples", "equity"),
    ("PEP", "PepsiCo", "Consumer Staples", "equity"),
    ("WMT", "Walmart", "Consumer Staples", "equity"),
    ("COST", "Costco", "Consumer Staples", "equity"),
    ("XOM", "Exxon Mobil", "Energy", "equity"),
    ("CVX", "Chevron", "Energy", "equity"),
    ("CAT", "Caterpillar", "Industrials", "equity"),
    ("BA", "Boeing", "Industrials", "equity"),
    ("GE", "GE Aerospace", "Industrials", "equity"),
    ("NEE", "NextEra Energy", "Utilities", "equity"),
    ("LIN", "Linde", "Materials", "equity"),
    ("AMT", "American Tower", "Real Estate", "equity"),
    ("SPY", "SPDR S&P 500 ETF", "Broad Market", "etf"),
    ("QQQ", "Invesco QQQ (Nasdaq-100)", "Broad Market", "etf"),
    ("IWM", "iShares Russell 2000", "Broad Market", "etf"),
    ("TLT", "iShares 20+ Year Treasury", "Fixed Income", "etf"),
    ("IEF", "iShares 7-10 Year Treasury", "Fixed Income", "etf"),
    ("LQD", "iShares IG Corporate Bond", "Fixed Income", "etf"),
    ("GLD", "SPDR Gold Shares", "Commodities", "etf"),
    ("USO", "United States Oil Fund", "Commodities", "etf"),
]
META = {t: {"ticker": t, "name": n, "sector": s, "asset_class": c} for t, n, s, c in UNIVERSE}
BENCHMARK = "SPY"

FF5_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
MOM_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip"


def _get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_prices(ticker: str, start: str = "2014-01-01") -> pd.DataFrame:
    p1 = int(datetime.fromisoformat(start).replace(tzinfo=UTC).timestamp())
    p2 = int(time.time())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1={p1}&period2={p2}"
        "&interval=1d&events=div%2Csplit&includeAdjustedClose=true"
    )
    data = json.loads(_get(url))["chart"]["result"][0]
    q = data["indicators"]["quote"][0]
    adj = data["indicators"]["adjclose"][0]["adjclose"]
    idx = pd.to_datetime(data["timestamp"], unit="s").normalize()
    df = pd.DataFrame({"close": q["close"], "adj_close": adj, "volume": q["volume"]}, index=idx)
    df.index.name = "date"
    return df.dropna(subset=["adj_close"])[~df.index.duplicated(keep="last")]


def _parse_french(raw: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw))
    text = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    start = next(i for i, line in enumerate(text) if line.strip().startswith(","))
    rows = []
    for line in text[start + 1 :]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0].isdigit() or len(parts[0]) != 8:
            if rows:
                break
            continue
        rows.append(parts)
    cols = ["date"] + [c.strip() for c in text[start].split(",")[1:]]
    df = pd.DataFrame(rows, columns=cols[: len(rows[0])])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df.set_index("date").astype(float) / 100.0


def market_dir() -> Path:
    d = settings().data_dir / "market"
    d.mkdir(parents=True, exist_ok=True)
    return d


MAX_DAILY_MOVE = 0.60  # a >60% one-day move in adjusted close is treated as a bad print, not news


def validate_prices(t: str, new: pd.DataFrame, old: pd.DataFrame | None) -> str | None:
    """Reason to reject a downloaded series, or None. Rejected series keep the previous cache."""
    if len(new) < 250:
        return f"only {len(new)} rows"
    if (new["adj_close"] <= 0).any() or (new["close"] <= 0).any():
        return "non-positive prices"
    jumps = new["adj_close"].pct_change().abs()
    if (jumps > MAX_DAILY_MOVE).any():
        day = jumps.idxmax().date()
        return f"{100 * jumps.max():.0f}% one-day move on {day} (bad print?)"
    if old is not None and len(old) and new.index[-1] < old.index[-1]:
        return f"older than cache ({new.index[-1].date()} < {old.index[-1].date()})"
    if new.index[-1] < pd.Timestamp.now().normalize() - pd.tseries.offsets.BDay(10):
        return f"source is stale (last bar {new.index[-1].date()})"
    return None


def refresh(tickers: list[str] | None = None, log=print) -> dict:
    """Download, validate, then atomically replace each cached series. Bad or failed downloads keep the
    previous file, so a flaky feed can degrade freshness but never corrupt the book."""
    d = market_dir()
    tickers = tickers or [t for t, *_ in UNIVERSE]
    ok, failed = [], {}
    for t in tickers:
        try:
            new = fetch_prices(t)
            path = d / f"{t}.csv"
            old = pd.read_csv(path, index_col="date", parse_dates=True) if path.exists() else None
            reason = validate_prices(t, new, old)
            if reason:
                failed[t] = f"rejected: {reason}"
            else:
                tmp = path.with_suffix(".csv.tmp")
                new.to_csv(tmp)
                tmp.replace(path)
                ok.append(t)
        except Exception as exc:  # network errors are reported, the old cache stays
            failed[t] = str(exc)[:120]
        time.sleep(0.35)
    try:
        ff = _parse_french(_get(FF5_URL))
        mom = _parse_french(_get(MOM_URL))
        mom.columns = ["MOM"]
        joined = ff.join(mom, how="inner")
        if len(joined) < 1000 or joined.abs().max().max() > 0.5:
            raise ValueError("factor file failed sanity checks")
        joined.to_csv(d / "factors.csv.tmp")
        (d / "factors.csv.tmp").replace(d / "factors.csv")
        factors = "updated"
    except Exception as exc:
        factors = f"failed: {exc}"[:150]
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "refreshed_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "tickers": ok,
                "failed": failed,
                "factors": factors,
            },
            indent=2,
        )
    )
    load.cache_clear()
    log(f"prices: {len(ok)} ok, {len(failed)} failed; factors {factors}")
    return {"updated": ok, "failed": failed, "factors": factors}


@dataclass(frozen=True)
class Market:
    prices: pd.DataFrame  # adjusted close, date x ticker
    close: pd.DataFrame  # unadjusted close (for share counts / notional)
    volume: pd.DataFrame
    factors: pd.DataFrame  # Mkt-RF, SMB, HML, RMW, CMA, RF, MOM (daily, decimal)
    refreshed_at: str
    returns: pd.DataFrame  # simple daily returns of adjusted close

    def last_date(self) -> pd.Timestamp:
        return self.prices.index[-1]

    def last_price(self, t: str) -> float:
        return float(self.close[t].dropna().iloc[-1])

    def adv_usd(self, t: str, days: int = 60) -> float:
        """Average daily traded value over the last `days` sessions."""
        v = (self.close[t] * self.volume[t]).dropna().tail(days)
        return float(v.mean()) if len(v) else 0.0


@lru_cache(maxsize=1)
def load() -> Market:
    d = market_dir()
    files = sorted(p for p in d.glob("*.csv") if p.stem != "factors")
    if not files:
        raise RuntimeError("No market data cached. Run `meridian refresh-data` (needs internet).")
    adj, close, vol = {}, {}, {}
    for f in files:
        df = pd.read_csv(f, index_col="date", parse_dates=True)
        adj[f.stem], close[f.stem], vol[f.stem] = df["adj_close"], df["close"], df["volume"]
    prices = pd.DataFrame(adj).sort_index()
    prices = prices[prices.index.day_of_week < 5].ffill(limit=3)
    factors = (
        pd.read_csv(d / "factors.csv", index_col="date", parse_dates=True)
        if (d / "factors.csv").exists()
        else pd.DataFrame()
    )
    manifest = d / "manifest.json"
    stamp = json.loads(manifest.read_text())["refreshed_at"] if manifest.exists() else "unknown"
    return Market(
        prices,
        pd.DataFrame(close).reindex(prices.index).ffill(limit=3),
        pd.DataFrame(vol).reindex(prices.index),
        factors,
        stamp,
        prices.pct_change(fill_method=None).iloc[1:],
    )


def quality(m: Market, max_age_days: int | None = None) -> dict:
    """Freshness and completeness of the loaded data. `stale` gates trade execution."""
    max_age = settings().max_data_age_days if max_age_days is None else max_age_days
    last = m.last_date().normalize()
    today = pd.Timestamp.now().normalize()
    age = max(0, len(pd.bdate_range(last, today)) - 1)
    last_row = m.close.iloc[-1]
    missing = sorted(t for t in META if t not in m.close.columns or pd.isna(last_row.get(t)))
    jumps = m.returns.tail(5).abs()
    spikes = sorted(t for t in jumps.columns if (jumps[t] > MAX_DAILY_MOVE).any())
    factor_lag = None if m.factors.empty else max(0, len(pd.bdate_range(m.factors.index[-1], last)) - 1)
    issues = []
    if max_age and age > max_age:
        issues.append(f"prices are {age} business days old (limit {max_age})")
    if missing:
        issues.append(f"no current price for {', '.join(missing)}")
    if spikes:
        issues.append(f"suspicious one-day moves in {', '.join(spikes)}")
    return {
        "as_of": str(last.date()),
        "age_business_days": age,
        "max_age_business_days": max_age,
        "stale": bool(max_age and age > max_age),
        "missing_tickers": missing,
        "suspicious_moves": spikes,
        "factor_lag_business_days": factor_lag,
        "refreshed_at": m.refreshed_at,
        "ok": not issues,
        "issues": issues,
    }


def annualise_vol(r: pd.Series | np.ndarray) -> float:
    return float(np.std(r, ddof=1) * np.sqrt(252))


if __name__ == "__main__":
    refresh()
