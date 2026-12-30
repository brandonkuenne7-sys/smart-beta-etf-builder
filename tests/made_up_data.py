"""
Made-up market data for running the whole refresh offline.

    python tests/made_up_data.py demo_cache.json
    PIPELINE_CACHE_PATH=demo_cache.json python dash_app.py

Replaces every download (Yahoo, SEC EDGAR, Ken French) with random numbers and
runs the real precompute_cache.py on top. The output is stamped
"synthetic": true, so validate_cache.py refuses to publish it and the dashboard
shows a warning banner. Nothing it produces says anything about real markets.
"""
import gzip
import os
import sys
import tempfile
import types

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import precompute_cache  # noqa: E402
import smart_beta_etf_builder as sb  # noqa: E402

START, END = "1999-12-01", "2026-12-01"
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
SIC_CODES = [3674, 7372, 2834, 6021, 1311, 5331, 4911, 3711]   # one per made-up industry
STOCKS = [f"FAKE{i:03d}" for i in range(80)]
CRASH = ("2026-06-22", "2026-11-20")   # a made-up fall in technology stocks
# Fund exposures in FACTORS order, loosely what each style would suggest.
FUND_BETAS = {
    "MTUM": [1.0, -0.1, -0.1, 0.0, 0.0, 0.4], "QUAL": [1.0, -0.1, 0.0, 0.2, 0.0, 0.0],
    "USMV": [0.75, -0.1, 0.0, 0.1, 0.2, 0.0], "VLUE": [1.0, 0.1, 0.5, 0.0, 0.0, -0.1],
    "RSP": [1.0, 0.15, 0.15, 0.1, 0.1, -0.1],
}
FUND_START = {"MTUM": "2013-04-18", "QUAL": "2013-07-18", "VLUE": "2013-04-18",
              "USMV": "2011-10-20", "RSP": "2003-05-01"}


class Market:
    """Random daily prices with a known factor structure."""

    def __init__(self, seed=7):
        self.rng = np.random.default_rng(seed)
        self.days = pd.bdate_range(START, pd.Timestamp(END) - pd.Timedelta(days=1))
        n = len(self.days)
        vol = np.array([0.0100, 0.0045, 0.0045, 0.0035, 0.0030, 0.0065])
        mean = np.array([0.08, 0.01, 0.01, 0.03, 0.01, 0.04]) / 252
        self.factors = pd.DataFrame(self.rng.normal(mean, vol, (n, 6)), self.days, FACTORS)
        years = self.days.year + self.days.dayofyear / 366
        self.t_bill = pd.Series(np.clip(2.5 + 2.5 * np.sin((years - 2003) / 3), 0.05, None), self.days)
        self.rf = self.t_bill / 100 / 252
        self.prices = {}
        crash = (self.days >= CRASH[0]) & (self.days <= CRASH[1])
        rally = (self.days >= "2025-06-01") & (self.days < CRASH[0])

        for i, t in enumerate(STOCKS + sb.CFG.universe):
            tech = i % len(SIC_CODES) < 2
            betas = self.rng.normal([1, 0, 0, 0, 0, 0], [0.25, 0.3, 0.35, 0.3, 0.3, 0.1])
            r = self.factors.to_numpy() @ betas + self.rf + self.rng.normal(0, 0.014, n)
            if tech:
                r = r + 0.0030 * rally - 0.0060 * crash
            self.prices[t] = self._price(r)
        # One takeover, one failure and one stock with a hole in its history.
        self.prices[STOCKS[0]].loc["2019-06-12":] = np.nan
        self.prices[STOCKS[1]].loc["2022-03-02":"2022-03-09"] *= 0.3
        self.prices[STOCKS[1]].loc["2022-03-10":] = np.nan
        self.prices[STOCKS[2]].loc["2021-05-04":"2021-05-14"] = np.nan

        self.prices["SPY"] = self._price(self.factors["Mkt-RF"] + self.rf)
        self.active_funds = {}

    def _price(self, daily):
        return pd.Series(50 * np.cumprod(1 + np.asarray(daily)), self.days)

    def fund(self, ticker):
        rng = np.random.default_rng(sum(map(ord, ticker)))
        betas = FUND_BETAS.get(ticker) or rng.normal([0.95, 0, 0, 0.05, 0, 0], [0.05, 0.15, 0.25, 0.1, 0.1, 0.05])
        noise = rng.normal(0, 0.0025, len(self.days))
        p = self._price(self.factors.to_numpy() @ np.array(betas) + self.rf + noise)
        p.loc[:pd.Timestamp(FUND_START.get(ticker, START)) - pd.Timedelta(days=1)] = np.nan
        return p

    def series(self, ticker):
        if ticker == "^IRX":
            return self.t_bill
        if ticker not in self.prices and not ticker.startswith("FAKE"):
            self.prices[ticker] = self.fund(ticker)
        return self.prices[ticker]

    # ---- stand-ins for the libraries' functions ----
    def download(self, tickers, start=None, end=None, **_):
        single = isinstance(tickers, str)
        frames = {}
        for t in [tickers] if single else tickers:
            p = self.series(t)
            p = p[(p.index >= pd.Timestamp(start)) & (p.index < pd.Timestamp(end))]
            frames[t] = pd.DataFrame({
                "Close": p, "Adj Close": p, "Stock Splits": 0.0,
                "Volume": np.where(p.notna(), 1e6 * (1 + sum(map(ord, t)) % 50), np.nan)})
        raw = pd.concat(frames, axis=1)
        return raw.swaplevel(axis=1) if single else raw   # yfinance's own two layouts

    def french(self, dataset, source, start=None, end=None):
        cols = ["Mom"] if "Momentum" in dataset else FACTORS[:5]
        daily = self.factors[cols].copy()
        if "Momentum" not in dataset:
            daily["RF"] = self.rf
        monthly = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
        monthly = monthly[(monthly.index >= pd.Period(start, "M")) & (monthly.index <= pd.Period("2026-10", "M"))]
        return {0: monthly * 100}


class FakeEdgar(sb.EdgarFundamentals):
    def __init__(self, cfg, close, splits):
        self.cfg, self.coverage_log, self._by_date = cfg, {}, {}

    def load(self, tickers):
        pass

    def ratios(self, d, tickers):
        rows = {}
        for t in tickers:
            rng = np.random.default_rng([sum(map(ord, t)), d.year])
            rows[t] = [rng.uniform(8, 60), rng.uniform(1, 12), rng.uniform(0, 0.5),
                       rng.uniform(20, 300), rng.uniform(0.02, 0.35)]
        return pd.DataFrame.from_dict(rows, orient="index", columns=[
            "trailingPE", "priceToBook", "returnOnEquity", "debtToEquity", "profitMargins"])

    def sic_codes(self, tickers):
        order = STOCKS + sb.CFG.universe
        return {t: SIC_CODES[order.index(t) % len(SIC_CODES)] for t in tickers}


def build(output):
    market = Market()
    sb.yf = types.SimpleNamespace(download=market.download)
    sb.pdr = types.SimpleNamespace(DataReader=market.french)
    sb.EdgarFundamentals = FakeEdgar
    with tempfile.TemporaryDirectory() as tmp:
        sb.CFG.membership_path = os.path.join(tmp, "membership.csv.gz")
        with gzip.open(sb.CFG.membership_path, "wt") as f:
            f.write('date,tickers\n2012-01-01,"' + ",".join(STOCKS) + '"\n')
        precompute_cache.main(["--end-date", END, "--output", output, "--synthetic"])


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "demo_cache.json")
