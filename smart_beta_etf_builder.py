# =============================================================================
# SMART BETA ETF BUILDER
# Designing, Backtesting, and Reporting on a Factor ETF
#
# Structured as Google Colab cells. Each "# %% CELL N" marker below is meant
# to be pasted into its own Colab cell (Colab recognizes the "# %%" syntax as
# a cell divider if you use "Insert > Code cell" / paste-per-block, or you can
# split manually). Run top to bottom.
#
# NOTE ON STRUCTURE: Cells 1-8 (and the Fama-French cell) define classes and
# functions only — importing this file elsewhere (e.g. dash_app.py) does NOT
# trigger a full backtest run. Cells 9-16 (the actual pipeline execution,
# charts, and memo) live inside main(), which only runs when you execute this
# file directly (`python smart_beta_etf_builder.py`) or call main() yourself
# from the last Colab cell. This is what lets dash_app.py reuse run_pipeline()
# and PerformanceAnalytics without re-triggering matplotlib windows.
# =============================================================================

# %% CELL 1 — Install & Imports
# -----------------------------------------------------------------------------
"""
!pip install -q yfinance pandas numpy scipy matplotlib seaborn plotly quantstats
"""

import os
import warnings
import traceback
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# The libraries below (yfinance, matplotlib, seaborn, scipy, statsmodels,
# pandas_datareader) are ONLY needed for the data-generation side of this
# project — DataPipeline (live Yahoo Finance pulls), the Colab/CLI charting
# in main(), PortfolioConstructor.min_variance's optimizer, and
# FamaFrenchAnalytics's regression. None of them are needed by the deployed
# Dash dashboard, which only reads the already-generated pipeline_cache.json.
#
# They're imported defensively (try/except, no hard failure) so that
# `import smart_beta_etf_builder` — and therefore `import dash_app` — still
# works on a minimal server install that only has pandas/numpy/plotly/dash.
# Run `pip install -r requirements.txt` (the full list) on your own machine
# before running precompute_cache.py or main(), which DO need these.
# -----------------------------------------------------------------------------
try:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import seaborn as sns
    _HAS_PLOTTING = True
except ImportError:
    plt = mticker = sns = None
    _HAS_PLOTTING = False

try:
    from scipy.optimize import minimize
except ImportError:
    minimize = None

try:
    import yfinance as yf
except ImportError:
    yf = None

warnings.filterwarnings("ignore")
if _HAS_PLOTTING:
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.titleweight"] = "bold"

pd.set_option("display.float_format", lambda x: f"{x:,.4f}")


# %% CELL 2 — Configuration
# -----------------------------------------------------------------------------
@dataclass
class Config:
    """Central configuration for the entire pipeline."""

    # Universe: a liquid large-cap subset for a fast, reliable demo run.
    # Swap in a full S&P 500 ticker list to scale up (expect slower fundamentals
    # pulls and more missing-data handling).
    universe: list = field(default_factory=lambda: [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "BRK-B", "JPM",
        "V", "UNH", "XOM", "JNJ", "PG", "MA", "HD", "MRK", "ABBV", "COST", "PEP",
        "KO", "AVGO", "WMT", "BAC", "CSCO", "ADBE", "CRM", "ACN", "MCD", "LIN",
    ])
    benchmark: str = "SPY"

    # Universe mode:
    #   "pit"   — point-in-time S&P 500. At each rebalance, the `pit_top_n` most
    #             liquid stocks (trailing average dollar volume) among the
    #             index's members ON THAT DATE. No hindsight in stock selection.
    #   "fixed" — the hardcoded `universe` list above (the original approach).
    #             Kept as a comparison run to measure how much picking today's
    #             winners in hindsight inflates results.
    universe_mode: str = "pit"
    pit_top_n: int = 50
    liquidity_lookback: int = 63           # trading days of dollar volume for the liquidity rank
    min_history_coverage: float = 0.95     # share of the factor lookback a stock needs prices for
    membership_path: str = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "data", "sp500_membership.csv.gz")
    history_buffer_days: int = 420         # extra calendar days of prices before start_date so
                                           # factor lookbacks are full from the first rebalance

    start_date: str = "2015-01-01"
    end_date: str = "2026-01-01"

    rebalance_freq: str = "M"          # monthly rebalancing
    top_pct: float = 0.5               # select top 50% of universe by factor score
    max_weight: float = 0.10           # single-name cap for optimized portfolios
    max_position_weight: float = 0.10  # single-name cap for factor-weighted portfolios
    transaction_cost_bps: float = 10.0  # 10 bps per unit of one-way turnover
    max_missing_pct: float = 0.10      # drop tickers missing more than this fraction of data
    risk_free_annual: float = 0.03     # fallback ONLY if the T-bill history can't be downloaded
    risk_free_ticker: str = "^IRX"     # 13-week US Treasury bill yield (percent, annual)

    # What happens to a holding whose prices stop for good (see Backtester).
    # Free data doesn't say why a stock stopped trading, so the last quotes decide:
    #   - fell by more than `delisting_distress_drop` from its high of the last
    #     `delisting_lookback` trading days -> treated as a failure and written
    #     down by a further `delisting_distress_return`. -30% is the average
    #     delisting return for performance-related delistings in Shumway (1997).
    #   - otherwise -> treated as a takeover, cashed out at the last price.
    delisting_distress_drop: float = 0.50
    delisting_lookback: int = 63
    delisting_distress_return: float = -0.30
    max_stale_days: int = 5            # prices ending this close to the end of the data = a lag, not a delisting

    momentum_lookback: int = 252
    momentum_skip: int = 21
    vol_lookback: int = 252

    # Reproducibility: fundamentals pulled from yfinance are a LIVE snapshot,
    # so re-running the notebook on a different day can shift Value/Quality
    # rankings even though the price history and universe are unchanged.
    # Caching to disk freezes the snapshot so results are identical across
    # reruns until you delete the cache file or set use_cached_fundamentals
    # = False to force a fresh pull.
    use_cached_fundamentals: bool = True
    fundamentals_cache_path: str = "/tmp/fundamentals_snapshot.csv"

    # Fundamentals source for Value / Quality:
    #   "edgar"    — point-in-time: each rebalance only sees figures from SEC
    #                filings that had been filed by that date (free; needs a
    #                contact email in SEC_CONTACT_EMAIL, per SEC fair-access rules).
    #   "snapshot" — today's yfinance ratios applied to every date (the original
    #                approach; has look-ahead bias).
    fundamentals_source: str = "edgar"
    edgar_cache_dir: str = "/tmp/edgar_cache"
    max_fundamental_age_days: int = 550   # ignore annual figures older than ~18 months


CFG = Config()


def month_end_values(s: pd.Series) -> pd.Series:
    """Last value of each calendar month, kept on its actual (trading-day) date."""
    s = s.dropna()
    return s[~s.index.to_period("M").duplicated(keep="last")]


# %% CELL 3 — Data Pipeline (Prices + Fundamentals)
# -----------------------------------------------------------------------------
class DataPipeline:
    """Handles all external data retrieval with defensive error handling."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def get_market_data(self, tickers: Optional[list] = None, batch_size: int = 100) -> dict:
        """
        Download daily market data for `tickers` (default: the fixed universe +
        benchmark), in batches. Returns a dict of DataFrames:
          prices — split- AND dividend-adjusted close (used for returns)
          close  — split-adjusted close (used with share counts for market cap)
          volume — daily share volume
          splits — split ratio on split dates, 0 otherwise
        Prices start `history_buffer_days` before start_date so momentum /
        volatility lookbacks are already full on the first rebalance.
        """
        if yf is None:
            raise ImportError(
                "yfinance isn't installed. This is only needed for live data pulls "
                "(precompute_cache.py) — run `pip install yfinance` in that environment. "
                "The deployed dashboard shouldn't hit this path since it reads from "
                "pipeline_cache.json instead."
            )
        if tickers is None:
            tickers = list(dict.fromkeys(self.cfg.universe + [self.cfg.benchmark]))
        start = (pd.Timestamp(self.cfg.start_date)
                 - pd.Timedelta(days=self.cfg.history_buffer_days)).strftime("%Y-%m-%d")
        print(f"Downloading price history for {len(tickers)} tickers "
              f"({start} -> {self.cfg.end_date}, incl. lookback buffer) ...")

        cols = {"prices": {}, "close": {}, "volume": {}, "splits": {}}
        missing = []
        for i in range(0, len(tickers), batch_size):
            batch = tickers[i:i + batch_size]
            try:
                raw = yf.download(
                    batch, start=start, end=self.cfg.end_date,
                    auto_adjust=False, actions=True,
                    progress=False, group_by="ticker", threads=True,
                )
            except Exception as e:
                raise RuntimeError(f"Price download failed: {e}") from e
            for t in batch:
                try:
                    sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                    adj = sub["Adj Close"]
                    if adj.notna().sum() == 0:
                        raise KeyError(t)
                    cols["prices"][t] = adj
                    cols["close"][t] = sub["Close"]
                    cols["volume"][t] = sub["Volume"]
                    cols["splits"][t] = (sub["Stock Splits"] if "Stock Splits" in sub
                                         else pd.Series(0.0, index=sub.index))
                except Exception:
                    missing.append(t)

        if missing:
            # yfinance's threaded batches occasionally drop a ticker (e.g. a
            # "database is locked" cache error). Retry those one at a time.
            retry, missing = missing, []
            for t in retry:
                try:
                    sub = yf.download(t, start=start, end=self.cfg.end_date, auto_adjust=False,
                                      actions=True, progress=False, threads=False)
                    if isinstance(sub.columns, pd.MultiIndex):
                        sub = sub.droplevel(1, axis=1) if sub.columns.nlevels > 1 else sub
                    adj = sub["Adj Close"]
                    if getattr(adj, "ndim", 1) > 1:
                        adj = adj.iloc[:, 0]
                    if adj.notna().sum() == 0:
                        raise KeyError(t)
                    col = lambda c: (sub[c].iloc[:, 0] if getattr(sub[c], "ndim", 1) > 1 else sub[c])
                    cols["prices"][t] = adj
                    cols["close"][t] = col("Close")
                    cols["volume"][t] = col("Volume")
                    cols["splits"][t] = col("Stock Splits") if "Stock Splits" in sub else pd.Series(0.0, index=sub.index)
                except Exception:
                    missing.append(t)
            if len(retry) > len(missing):
                print(f"  recovered {len(retry) - len(missing)} tickers on individual retry")

        if missing:
            preview = ", ".join(sorted(missing)[:15])
            more = f" (+{len(missing) - 15} more)" if len(missing) > 15 else ""
            print(f"  [warn] no price data for {len(missing)} tickers "
                  f"(typically delisted/acquired): {preview}{more}")

        prices = pd.DataFrame(cols["prices"]).sort_index().dropna(axis=1, how="all")
        out = {"prices": prices}
        for k in ("close", "volume", "splits"):
            out[k] = pd.DataFrame(cols[k]).sort_index().reindex(index=prices.index, columns=prices.columns)
        out["splits"] = out["splits"].fillna(0.0)
        print(f"Retrieved prices for {prices.shape[1]} tickers, "
              f"{prices.shape[0]} trading days.")
        return out

    def get_prices(self, tickers: Optional[list] = None, with_volume: bool = False):
        """Backward-compatible wrapper around get_market_data()."""
        data = self.get_market_data(tickers)
        return (data["prices"], data["volume"]) if with_volume else data["prices"]

    def get_risk_free(self) -> Optional[pd.Series]:
        """
        Month-end 13-week T-bill yield as a decimal annual rate (0.05 = 5%), or
        None if it can't be downloaded (metrics then use the fixed fallback).
        The quoted yield is used as is; converting it to a bond-equivalent yield
        would add at most ~0.2 points when rates are near 5%.
        """
        start = (pd.Timestamp(self.cfg.start_date) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
        for _ in range(3):
            try:
                raw = yf.download(self.cfg.risk_free_ticker, start=start, end=self.cfg.end_date,
                                  auto_adjust=False, progress=False, threads=False)
                close = raw["Close"]
                if getattr(close, "ndim", 1) > 1:
                    close = close.iloc[:, 0]
                close = close.dropna()
                if len(close):
                    return month_end_values(close) / 100.0
            except Exception as e:
                print(f"  [warn] T-bill download failed: {e}")
        print(f"  [warn] no T-bill history; using a fixed {self.cfg.risk_free_annual:.1%} risk-free rate")
        return None

    def get_fundamentals(self, tickers: Optional[list] = None,
                         cache_path: Optional[str] = None) -> pd.DataFrame:
        """
        Best-effort fundamentals snapshot via yfinance `.info`.
        NOTE: this is a CURRENT snapshot, not point-in-time history, which
        introduces look-ahead bias in a rigorous backtest. Acceptable for a
        research prototype; see README Section 15 for the production fix
        (Financial Modeling Prep / SEC EDGAR point-in-time fundamentals).

        For run-to-run REPRODUCIBILITY, this snapshot is cached to disk by
        default (see Config.use_cached_fundamentals) so Value/Quality
        rankings don't silently drift if you re-run the notebook on a
        different day. Delete the cache file (or set the flag to False) to
        force a fresh pull.
        """
        tickers = list(tickers) if tickers is not None else list(self.cfg.universe)
        cache_path = cache_path or self.cfg.fundamentals_cache_path
        if self.cfg.use_cached_fundamentals and os.path.exists(cache_path):
            cached = pd.read_csv(cache_path, index_col="ticker")
            if set(tickers).issubset(set(cached.index)):
                print(f"Loaded cached fundamentals snapshot from "
                      f"{cache_path} (delete this file, or set "
                      f"use_cached_fundamentals=False, to refresh).")
                return cached.reindex(tickers)

        records = []
        if yf is None:
            raise ImportError(
                "yfinance isn't installed and no cached fundamentals snapshot was found. "
                "Run `pip install yfinance` in the environment where you run "
                "precompute_cache.py."
            )
        print(f"Pulling fundamentals for {len(tickers)} tickers ...")
        for t in tickers:
            try:
                info = yf.Ticker(t).info
                records.append({
                    "ticker": t,
                    "trailingPE": info.get("trailingPE", np.nan),
                    "priceToBook": info.get("priceToBook", np.nan),
                    "returnOnEquity": info.get("returnOnEquity", np.nan),
                    "debtToEquity": info.get("debtToEquity", np.nan),
                    "profitMargins": info.get("profitMargins", np.nan),
                })
            except Exception as e:
                print(f"  [warn] fundamentals failed for {t}: {e}")
                records.append({"ticker": t})
        fdf = pd.DataFrame(records).set_index("ticker")

        if self.cfg.use_cached_fundamentals:
            fdf.to_csv(cache_path)
            print(f"Cached fundamentals snapshot to {cache_path}")

        return fdf


# Ticker renames where Yahoo Finance keeps the full price history under the
# NEW symbol only. The membership file records the symbol in use at the time,
# so without this map, e.g., Facebook would be missing before it became META.
# Only renames of the same company (not mergers into a different company).
TICKER_RENAMES = {
    "FB": "META", "PCLN": "BKNG", "ANTM": "ELV", "UTX": "RTX", "ABC": "COR",
    "HRS": "LHX", "BBT": "TFC", "SYMC": "GEN", "NLOK": "GEN", "KORS": "CPRI",
    "WLTW": "WTW", "DWDP": "DD", "ADS": "BFH", "FBHS": "FBIN", "PKI": "RVTY",
    "RE": "EG", "FLT": "CPAY", "CDAY": "DAY", "COG": "CTRA",
}


def load_sp500_membership(path: str) -> pd.Series:
    """
    Historical S&P 500 membership, one row per date the index changed
    (source: github.com/fja05680/sp500). Returns a Series indexed by date
    whose values are frozensets of tickers in Yahoo format (BRK.B -> BRK-B,
    renamed symbols mapped to their current one).
    """
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    return pd.Series(
        [frozenset(TICKER_RENAMES.get(t.strip(), t.strip()).replace(".", "-")
                   for t in row.split(",") if t.strip())
         for row in df["tickers"]],
        index=pd.DatetimeIndex(df["date"]),
    )


class UniverseSelector:
    """
    Decides which stocks are investable on a given date, using only
    information available on that date.

    fixed mode: every stock in the (pre-cleaned) fixed universe.
    pit mode:   S&P 500 members as of that date, with enough price history for
                the factor lookbacks, ranked by trailing average dollar volume;
                the top `pit_top_n` are kept.
    """

    def __init__(self, cfg: Config, prices: pd.DataFrame,
                 volume: Optional[pd.DataFrame] = None,
                 membership: Optional[pd.Series] = None,
                 quoted: Optional[pd.DataFrame] = None):
        """`quoted`: True where a stock really had a price that day. `prices` may be
        forward-filled over short gaps, which would otherwise let a stock that
        stopped trading a few days ago still look buyable."""
        self.cfg = cfg
        self.prices = prices
        self.quoted = prices.notna() if quoted is None else quoted
        self.membership = membership
        need = cfg.momentum_lookback + cfg.momentum_skip
        self._coverage = prices.notna().rolling(need, min_periods=1).mean()
        self._dollar_vol = None
        if volume is not None:
            self._dollar_vol = (prices * volume).rolling(
                cfg.liquidity_lookback, min_periods=int(cfg.liquidity_lookback * 0.8)).mean()
        self._cache = {}
        self.coverage_log = {}   # date -> [index members, members with prices, selected]

    def members_at(self, date: pd.Timestamp) -> frozenset:
        i = self.membership.index.searchsorted(date, side="right") - 1
        return self.membership.iloc[i] if i >= 0 else frozenset()

    def eligible(self, date: pd.Timestamp) -> list:
        if date in self._cache:
            return self._cache[date]
        has_price = self.quoted.loc[date]
        has_history = self._coverage.loc[date] >= self.cfg.min_history_coverage
        usable = has_price & has_history

        if self.cfg.universe_mode == "pit":
            members = self.members_at(date)
            in_panel = [t for t in members if t in self.prices.columns]
            priced = [t for t in in_panel if has_price[t]]
            candidates = [t for t in in_panel if usable[t]]
            dv = self._dollar_vol.loc[date, candidates].dropna().sort_values(ascending=False)
            names = sorted(dv.index[: self.cfg.pit_top_n])
            self.coverage_log[date] = [len(members), len(priced), len(names)]
        else:
            names = [t for t in self.prices.columns if usable[t]]

        self._cache[date] = names
        return names


class EdgarFundamentals:
    """
    Point-in-time fundamentals from SEC EDGAR's free XBRL "company facts" API.

    For a rebalance date d, every figure comes from a filing whose `filed`
    date is on or before d — exactly what an investor could have known then.
      - Flow items (net income, revenue): the latest FISCAL-YEAR figure
        (10-K style, ~12-month duration) available at d.
      - Balance-sheet items (equity, liabilities, shares): the latest
        quarterly or annual figure available at d.
      - Market cap = split-adjusted close on d x reported share count x any
        splits after the share-count date (so splits don't distort it).
    Figures older than `max_fundamental_age_days` are treated as missing.

    Output columns match the original yfinance snapshot (trailingPE,
    priceToBook, returnOnEquity, debtToEquity, profitMargins), so the factor
    definitions in FactorEngine are unchanged.
    """

    TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
    FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
    PROFILE_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
    TAGS = {
        "net_income": [("us-gaap", "NetIncomeLoss"), ("us-gaap", "ProfitLoss"),
                       ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic")],
        "revenue": [("us-gaap", "Revenues"),
                    ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
                    ("us-gaap", "SalesRevenueNet"),
                    ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
                    ("us-gaap", "SalesRevenueGoodsNet")],
        "equity": [("us-gaap", "StockholdersEquity"),
                   ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")],
        "liabilities": [("us-gaap", "Liabilities")],
        "liab_and_equity": [("us-gaap", "LiabilitiesAndStockholdersEquity")],
        "shares": [("dei", "EntityCommonStockSharesOutstanding"),
                   ("us-gaap", "CommonStockSharesOutstanding"),
                   ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding")],
    }
    FLOW_ITEMS = {"net_income", "revenue"}

    def __init__(self, cfg: Config, close: pd.DataFrame, splits: pd.DataFrame):
        self.cfg = cfg
        self.close = close
        self.splits = splits
        email = os.environ.get("SEC_CONTACT_EMAIL", "").strip()
        if not email:
            raise RuntimeError(
                "SEC EDGAR requires a contact email in the User-Agent. Set the "
                "SEC_CONTACT_EMAIL environment variable (a GitHub Actions secret in the "
                "monthly workflow), or use Config.fundamentals_source = 'snapshot'.")
        self.user_agent = f"smart-beta-etf-builder research {email}"
        os.makedirs(cfg.edgar_cache_dir, exist_ok=True)
        self._facts = {}       # ticker -> {item: DataFrame(end, start, filed, val)}
        self._by_date = {}     # date -> DataFrame of ratios for all loaded tickers
        self.coverage_log = {} # date -> [names, with value inputs, with quality inputs]

    # ---- download ------------------------------------------------------------
    def _get_json(self, url: str):
        import json
        import time
        import urllib.request
        last = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={
                    "User-Agent": self.user_agent, "Accept-Encoding": "gzip"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                    if r.headers.get("Content-Encoding") == "gzip":
                        import gzip
                        data = gzip.decompress(data)
                time.sleep(0.12)   # stay under SEC's 10 requests/second limit
                return json.loads(data)
            except Exception as e:
                last = e
                if getattr(e, "code", None) == 404:
                    return None
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"SEC request failed: {url}: {last}")

    def _parse(self, facts: dict) -> dict:
        out = {}
        for item, tags in self.TAGS.items():
            frames = []
            for priority, (ns, tag) in enumerate(tags):
                units = facts.get("facts", {}).get(ns, {}).get(tag, {}).get("units", {})
                rows = units.get("shares" if item == "shares" else "USD", [])
                if not rows:
                    continue
                df = pd.DataFrame(rows)
                if "start" not in df:
                    df["start"] = pd.NaT
                df = df[["start", "end", "filed", "val", "accn"]].copy()
                df["priority"] = priority
                frames.append(df)
            if not frames:
                continue
            df = pd.concat(frames, ignore_index=True)
            for c in ("start", "end", "filed"):
                df[c] = pd.to_datetime(df[c], errors="coerce")
            df = df.dropna(subset=["end", "filed", "val"])
            if item in self.FLOW_ITEMS:
                days = (df["end"] - df["start"]).dt.days
                df = df[(days >= 350) & (days <= 380)]
            if item == "shares":
                # Multi-class issuers sometimes report one row per class in the
                # same filing: sum them.
                df = (df.groupby(["end", "filed", "accn", "priority"], as_index=False)["val"].sum())
            out[item] = df.sort_values(["filed", "end"]).reset_index(drop=True)
        return out

    def _cik_by_ticker(self) -> dict:
        import json
        mapping_path = os.path.join(self.cfg.edgar_cache_dir, "company_tickers.json")
        if os.path.exists(mapping_path):
            mapping = json.load(open(mapping_path))
        else:
            mapping = self._get_json(self.TICKERS_URL)
            json.dump(mapping, open(mapping_path, "w"))
        return {v["ticker"].upper(): int(v["cik_str"]) for v in mapping.values()}

    def sic_codes(self, tickers: list) -> dict:
        """{ticker: SIC industry code} from each company's SEC profile. Tickers the
        SEC no longer lists (mostly delisted) are left out."""
        import json
        ciks, out = self._cik_by_ticker(), {}
        path = os.path.join(self.cfg.edgar_cache_dir, "sic_codes.json")
        known = json.load(open(path)) if os.path.exists(path) else {}
        for t in tickers:
            cik = ciks.get(t.upper())
            if cik is None:
                continue
            if t not in known:
                known[t] = (self._get_json(self.PROFILE_URL.format(cik=cik)) or {}).get("sic") or None
            if known[t]:
                out[t] = int(known[t])
        json.dump(known, open(path, "w"))
        return out

    def load(self, tickers: list):
        import json
        cik_by_ticker = self._cik_by_ticker()

        todo = [t for t in tickers if t not in self._facts]
        print(f"Loading point-in-time fundamentals from SEC EDGAR for {len(todo)} tickers ...")
        no_cik = []
        for t in todo:
            cik = cik_by_ticker.get(t.upper())
            if cik is None:
                no_cik.append(t)
                continue
            path = os.path.join(self.cfg.edgar_cache_dir, f"CIK{cik:010d}.json")
            if os.path.exists(path):
                facts = json.load(open(path))
            else:
                facts = self._get_json(self.FACTS_URL.format(cik=cik)) or {}
                # keep only what we use, so retries don't re-download
                slim = {"facts": {ns: {tag: facts.get("facts", {}).get(ns, {}).get(tag)
                                        for _, tag in sum(self.TAGS.values(), []) if _ == ns
                                        and facts.get("facts", {}).get(ns, {}).get(tag)}
                                  for ns in ("us-gaap", "dei")}}
                json.dump(slim, open(path, "w"))
                facts = slim
            self._facts[t] = self._parse(facts)
        if no_cik:
            print(f"  [warn] no current SEC CIK for {len(no_cik)} tickers: {', '.join(sorted(no_cik)[:15])}")

    # ---- point-in-time lookup -------------------------------------------------
    def _latest(self, df: pd.DataFrame, d: pd.Timestamp):
        known = df[df["filed"] <= d]
        if known.empty:
            return None
        known = known[known["end"] >= d - pd.Timedelta(days=self.cfg.max_fundamental_age_days)]
        if known.empty:
            return None
        best = known.sort_values(["end", "priority", "filed"], ascending=[False, True, False]).iloc[0]
        return best

    def _split_factor_after(self, ticker: str, when: pd.Timestamp) -> float:
        s = self.splits[ticker]
        s = s[(s.index > when) & (s > 0)]
        return float(s.prod()) if len(s) else 1.0

    def ratios(self, d: pd.Timestamp, tickers: list) -> pd.DataFrame:
        rows = {}
        for t in tickers:
            f = self._facts.get(t, {})
            get = {k: (self._latest(f[k], d) if k in f else None) for k in self.TAGS}
            ni = get["net_income"]["val"] if get["net_income"] is not None else np.nan
            rev = get["revenue"]["val"] if get["revenue"] is not None else np.nan
            eq = get["equity"]["val"] if get["equity"] is not None else np.nan
            if get["liabilities"] is not None:
                liab = get["liabilities"]["val"]
            elif get["liab_and_equity"] is not None and np.isfinite(eq):
                liab = get["liab_and_equity"]["val"] - eq
            else:
                liab = np.nan
            mcap = np.nan
            sh = get["shares"]
            if sh is not None and t in self.close.columns and d in self.close.index:
                px = self.close.at[d, t]
                if np.isfinite(px) and sh["val"] > 0:
                    mcap = px * sh["val"] * self._split_factor_after(t, sh["end"])
            pos_eq = np.isfinite(eq) and eq > 0
            rows[t] = {
                "trailingPE": mcap / ni if np.isfinite(ni) and ni != 0 else np.nan,
                "priceToBook": mcap / eq if np.isfinite(eq) and eq != 0 else np.nan,
                "returnOnEquity": ni / eq if pos_eq else np.nan,
                "debtToEquity": 100.0 * liab / eq if pos_eq and np.isfinite(liab) else np.nan,
                "profitMargins": ni / rev if np.isfinite(rev) and rev > 0 else np.nan,
            }
        df = pd.DataFrame.from_dict(rows, orient="index",
                                    columns=["trailingPE", "priceToBook", "returnOnEquity",
                                             "debtToEquity", "profitMargins"])
        return df

    def as_of(self, d: pd.Timestamp, tickers: list) -> pd.DataFrame:
        key = (d, tuple(tickers))
        if key not in self._by_date:
            df = self.ratios(d, tickers)
            self._by_date[key] = df
            if d not in self.coverage_log:
                value_ok = df[["trailingPE", "priceToBook"]].notna().any(axis=1).sum()
                quality_ok = df[["returnOnEquity", "profitMargins"]].notna().any(axis=1).sum()
                self.coverage_log[d] = [len(tickers), int(value_ok), int(quality_ok)]
        return self._by_date[key]


# %% CELL 4 — Data Cleaning
# -----------------------------------------------------------------------------
class DataCleaner:
    """Cleans the raw price panel prior to factor computation and backtesting."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def clean_prices(self, prices: pd.DataFrame) -> pd.DataFrame:
        missing_pct = prices.isna().mean()
        keep = missing_pct[missing_pct <= self.cfg.max_missing_pct].index
        dropped = set(prices.columns) - set(keep)
        if dropped:
            print(f"Dropping {len(dropped)} tickers with excessive missing data: "
                  f"{sorted(dropped)}")
        cleaned = prices[keep].copy()

        # Forward-fill only short gaps (e.g., holidays/glitches), not extended
        # halts or delistings, to avoid manufacturing artificial flat returns.
        cleaned = cleaned.ffill(limit=5)
        cleaned = cleaned.dropna(how="any")  # ensure a fully aligned panel
        return cleaned


# %% CELL 5 — Factor Engine
# -----------------------------------------------------------------------------
class FactorEngine:
    """Computes cross-sectional factor scores from price and fundamental data."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    @staticmethod
    def _zscore(s: pd.Series) -> pd.Series:
        s = s.replace([np.inf, -np.inf], np.nan)
        lo, hi = s.quantile(0.01), s.quantile(0.99)
        s = s.clip(lo, hi)
        return (s - s.mean()) / (s.std(ddof=0) + 1e-9)

    def momentum_score(self, prices: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
        """12-1 momentum: 12-month return, skipping the most recent month."""
        window = prices.loc[:as_of].tail(
            self.cfg.momentum_lookback + self.cfg.momentum_skip)
        if len(window) < self.cfg.momentum_lookback:
            return pd.Series(dtype=float)
        p_end = window.iloc[-self.cfg.momentum_skip - 1]
        p_start = window.iloc[0]
        raw = (p_end / p_start) - 1
        return self._zscore(raw)

    def low_vol_score(self, prices: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
        """Inverse realized volatility -> higher score = lower risk."""
        window = prices.loc[:as_of].tail(self.cfg.vol_lookback)
        if len(window) < 30:
            return pd.Series(dtype=float)
        rets = window.pct_change().dropna()
        vol = rets.std()
        return self._zscore(-vol)  # negate: low vol -> high score

    def value_score(self, fundamentals: pd.DataFrame) -> pd.Series:
        pe = fundamentals["trailingPE"].replace(0, np.nan)
        pb = fundamentals["priceToBook"].replace(0, np.nan)
        earnings_yield = 1.0 / pe
        book_yield = 1.0 / pb
        composite = pd.concat(
            [self._zscore(earnings_yield), self._zscore(book_yield)], axis=1
        ).mean(axis=1)
        return composite

    def quality_score(self, fundamentals: pd.DataFrame) -> pd.Series:
        roe = self._zscore(fundamentals["returnOnEquity"])
        margin = self._zscore(fundamentals["profitMargins"])
        leverage = self._zscore(-fundamentals["debtToEquity"])  # lower D/E is better
        composite = pd.concat([roe, margin, leverage], axis=1).mean(axis=1)
        return composite

    def multi_factor_score(self, *scores: pd.Series) -> pd.Series:
        aligned = pd.concat(scores, axis=1)
        return aligned.mean(axis=1)


# %% CELL 6 — Portfolio Constructor
# -----------------------------------------------------------------------------
class PortfolioConstructor:
    """Translates factor scores (or none, for equal weight) into portfolio weights."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def equal_weight(self, tickers: list) -> pd.Series:
        n = len(tickers)
        return pd.Series(1.0 / n, index=tickers)

    def factor_weighted(self, scores: pd.Series) -> pd.Series:
        """Select top `top_pct` by score, weight proportionally to score rank."""
        scores = scores.dropna()
        n_select = max(1, int(len(scores) * self.cfg.top_pct))
        top = scores.sort_values(ascending=False).head(n_select)
        shifted = top - top.min() + 1e-6  # ensure strictly positive weights
        weights = shifted / shifted.sum()
        return self.cap_weights(weights, self.cfg.max_position_weight)

    @staticmethod
    def cap_weights(weights: pd.Series, cap: float) -> pd.Series:
        """Cap any single name at `cap`, spreading the excess pro-rata across the
        names still below the cap. Falls back to equal weight if the cap can't
        be met (fewer than 1/cap names)."""
        if cap is None or cap >= 1 or len(weights) == 0:
            return weights
        if len(weights) * cap < 1.0:
            return pd.Series(1.0 / len(weights), index=weights.index)
        w = weights.astype(float).copy()
        for _ in range(100):
            over = w > cap + 1e-12
            if not over.any():
                break
            excess = (w[over] - cap).sum()
            w[over] = cap
            under = w < cap - 1e-12
            w[under] += excess * w[under] / w[under].sum()
        return w / w.sum()

    def min_variance(self, returns: pd.DataFrame) -> pd.Series:
        """
        Constrained minimum-variance optimization:
            minimize   w' Σ w
            subject to sum(w) = 1, 0 <= w_i <= max_weight
        """
        if minimize is None:
            raise ImportError(
                "scipy isn't installed. This is only needed for live pipeline runs "
                "(precompute_cache.py) — run `pip install scipy` in that environment."
            )
        cov = returns.cov().values
        n = cov.shape[0]
        tickers = returns.columns

        def objective(w):
            return w @ cov @ w

        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        bounds = [(0.0, self.cfg.max_weight)] * n
        w0 = np.ones(n) / n

        result = minimize(
            objective, w0, method="SLSQP", bounds=bounds,
            constraints=constraints, options={"maxiter": 500, "ftol": 1e-10},
        )
        if not result.success:
            print(f"  [warn] min-variance optimizer did not converge cleanly: "
                  f"{result.message}. Falling back to equal weight.")
            return self.equal_weight(list(tickers))
        weights = pd.Series(result.x, index=tickers)
        weights[weights < 1e-4] = 0.0
        return weights / weights.sum()


# %% CELL 7 — Backtesting Engine
# -----------------------------------------------------------------------------
class Backtester:
    """
    Simulates monthly rebalancing for a given weighting strategy.

    Timing (no look-ahead):
      - Weights are decided at the CLOSE of a rebalance date, using data up to
        and including that date, and start earning returns on the NEXT trading day.
      - Rebalance dates are the last TRADING day of each month.
      - The initial portfolio is formed at the close of the last trading day
        before start_date, so every strategy is invested from day one (the
        price history before start_date is only used for factor lookbacks).
        Equity curves start at $1 on that formation date.

    Between rebalances the portfolio is simply held: each position is tracked in
    dollars, so weights drift with prices. At a rebalance, turnover is measured
    from the drifted weights to the new targets and charged at
    `transaction_cost_bps`. Turnover is one-way, counting cash as a position:
    selling 10% of the portfolio to buy 10% of something else is 10%, and the
    initial purchase out of cash is 100%.

    Missing prices are never read as "0% return and move on":
      - A gap that ends (the stock trades again later): held at its last price,
        and the whole move is booked on the day the price returns.
      - Prices that end for good: the position is closed on the first missing
        day — at the last price if it looks like a takeover, or with a further
        write-down if it looks like a failure (see Config.delisting_*). The
        proceeds sit in cash, earning nothing, until the next rebalance.
        Whether prices ever come back is only used for this bookkeeping, never
        to decide what to buy.
    """

    def __init__(self, cfg: Config, prices: pd.DataFrame):
        self.cfg = cfg
        self.prices = prices
        idx = prices.index
        self.sim_index = idx[idx >= pd.Timestamp(cfg.start_date)]
        if len(self.sim_index) == 0:
            raise ValueError("No price data on or after start_date.")
        before = idx[idx < self.sim_index[0]]
        if len(before):
            self.formation_date = before[-1]
        else:   # nothing earlier: buy at the first close, start earning the day after
            self.formation_date, self.sim_index = self.sim_index[0], self.sim_index[1:]
        self.curve_index = self.sim_index.insert(0, self.formation_date)

        self._px = prices.to_numpy(dtype=float)
        self._col = {t: i for i, t in enumerate(prices.columns)}
        has = np.isfinite(self._px)
        n = len(idx)
        self._last_quote = np.where(has.any(axis=0), n - 1 - has[::-1].argmax(axis=0), -1)
        self._ends_early = self._last_quote < n - 1 - cfg.max_stale_days

    def rebalance_dates(self) -> pd.DatetimeIndex:
        idx = self.sim_index
        month_ends = idx.to_series().groupby(idx.to_period("M")).max()
        return pd.DatetimeIndex(month_ends.values)

    @staticmethod
    def _turnover(new: pd.Series, old: pd.Series) -> float:
        """One-way turnover between two sets of weights; whatever a set doesn't
        invest is cash, and moving in or out of cash counts."""
        names = new.index.union(old.index)
        moved = (new.reindex(names, fill_value=0) - old.reindex(names, fill_value=0)).abs().sum()
        return float((moved + abs(new.sum() - old.sum())) / 2.0)

    def _target_weights(self, weight_func, date, name: str) -> Optional[pd.Series]:
        """Clean long-only targets for `date`, or None to leave the portfolio alone.
        Weights summing to less than 1 leave the rest in cash."""
        try:
            w = weight_func(date).astype(float)
            w = w[w > 0]
            invested = min(w.sum(), 1.0)
            row = self.prices.index.get_loc(date)
            quoted = [t in self._col and np.isfinite(self._px[row, self._col[t]]) for t in w.index]
            w = w[quoted]   # can't trade a stock with no price today
            if w.sum() <= 0:
                raise ValueError("no positive weights")
            return w / w.sum() * invested
        except Exception as e:
            print(f"  [warn] {name}: weight_func failed on {date.date()}: {e} — no trades this month")
            return None

    def _delisting_return(self, col: int) -> tuple:
        """(treatment, final return) for a stock whose prices have ended for good."""
        end = self._last_quote[col] + 1
        recent = self._px[max(0, end - self.cfg.delisting_lookback):end, col]
        drop = recent[-1] / np.nanmax(recent) - 1
        if drop < -self.cfg.delisting_distress_drop:
            return "written down as a failure", self.cfg.delisting_distress_return
        return "cashed out as a takeover", 0.0

    def run(self, weight_func, name: str, track_pnl: bool = False) -> dict:
        """
        weight_func(as_of_date) -> pd.Series of weights (tickers -> weight)
        Runs the full historical simulation and returns the equity curve, the
        target weights and turnover at each rebalance, and the delisting log.
        track_pnl=True also returns each day's dollar gain per stock and the
        trading costs, which add up exactly to the change in the equity curve.
        """
        rebal = set(self.rebalance_dates())
        weight_history, turnover_history, costs, pnl, delistings = {}, {}, {}, {}, []
        cols = np.array([], dtype=int)    # columns held
        dollars = last_px = np.array([])  # position values, and the last price each was marked at
        cash = 1.0

        def rebalance(date):
            nonlocal cols, dollars, last_px, cash
            value = dollars.sum() + cash
            drifted = pd.Series(dollars / value, index=self.prices.columns[cols])
            target = self._target_weights(weight_func, date, name)
            if target is None:
                weight_history[date], turnover_history[date] = drifted, 0.0
                return
            turnover = self._turnover(target, drifted)
            costs[date] = value * turnover * self.cfg.transaction_cost_bps / 10000.0
            value -= costs[date]
            cols = np.array([self._col[t] for t in target.index])
            dollars = target.to_numpy() * value
            cash = value - dollars.sum()
            last_px = self._px[self.prices.index.get_loc(date), cols]
            weight_history[date], turnover_history[date] = target, turnover

        rebalance(self.formation_date)
        values = [1.0]
        first_row = self.prices.index.get_loc(self.sim_index[0]) if len(self.sim_index) else 0
        for row, date in enumerate(self.sim_index, start=first_row):
            today = self._px[row, cols]
            has_quote = np.isfinite(today)
            before = dollars
            dollars = dollars * np.where(has_quote, today / last_px, 1.0)
            last_px = np.where(has_quote, today, last_px)

            gone = self._ends_early[cols] & (row > self._last_quote[cols])
            if gone.any():
                for i in np.flatnonzero(gone):
                    treatment, final = self._delisting_return(cols[i])
                    delistings.append({
                        "ticker": str(self.prices.columns[cols[i]]), "date": str(date.date()),
                        "weight": float(dollars[i] / (dollars.sum() + cash)),
                        "treatment": treatment, "return": final})
                    dollars[i] *= 1 + final
                    cash += dollars[i]
            if track_pnl:
                pnl[date] = pd.Series(dollars - before, index=self.prices.columns[cols])
            if gone.any():
                cols, dollars, last_px = cols[~gone], dollars[~gone], last_px[~gone]

            values.append(dollars.sum() + cash)
            if date in rebal:
                rebalance(date)   # decided at today's close, earns from tomorrow

        out = {
            "name": name,
            "equity_curve": pd.Series(values, index=self.curve_index),
            "weight_history": weight_history,
            "turnover_history": pd.Series(turnover_history),
            "delistings": delistings,
        }
        if track_pnl:
            out["pnl"], out["costs"] = pnl, pd.Series(costs)
        return out


def buy_and_hold(prices: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Growth of $1 invested at the close of index[0], valued on each date in `index`."""
    p = prices.dropna()
    p = p.reindex(p.index.union(index)).ffill().reindex(index)
    return p / p.iloc[0]


def average_turnover(turnover_history: pd.Series) -> float:
    """Mean monthly turnover, leaving out the initial purchase (not a rebalance)."""
    return float(turnover_history.sort_index().iloc[1:].mean())


# %% CELL 8 — Performance Analytics
# -----------------------------------------------------------------------------
class PerformanceAnalytics:
    """
    Computes standard risk/return metrics from an equity curve.

    risk_free: month-end annual T-bill yields (decimal). Each day is charged the
    yield known at the end of the PREVIOUS month, divided by 252. Without it,
    every day uses the fixed Config.risk_free_annual.
    """

    def __init__(self, cfg: Config, risk_free: Optional[pd.Series] = None):
        self.cfg = cfg
        self.risk_free = risk_free.sort_index() if risk_free is not None and len(risk_free) else None

    def daily_risk_free(self, dates: pd.DatetimeIndex) -> pd.Series:
        if self.risk_free is None:
            return pd.Series(self.cfg.risk_free_annual / 252.0, index=dates)
        # last month-end strictly before each month; the first rate covers anything earlier
        months = self.risk_free.index.to_period("M")
        i = np.maximum(months.searchsorted(dates.to_period("M"), side="left") - 1, 0)
        return pd.Series(self.risk_free.to_numpy()[i] / 252.0, index=dates)

    def compute_metrics(self, equity_curve: pd.Series, benchmark_curve: Optional[pd.Series] = None) -> dict:
        """
        Sharpe  = mean(excess) / standard deviation(excess) x sqrt(252)
        Sortino = mean(excess) / downside deviation x sqrt(252), where downside
                  deviation = sqrt(mean(min(excess, 0)^2)) over ALL days.
        `excess` is the daily return minus that day's T-bill return.
        """
        rets = equity_curve.pct_change().dropna()
        excess = rets - self.daily_risk_free(rets.index)
        # Calendar time, so yearly returns agree with those on the Manager X-Ray tab.
        n_years = (equity_curve.index[-1] - equity_curve.index[0]).days / 365.25

        cagr = ((equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1 / n_years) - 1
                if n_years > 0 else np.nan)
        ann_vol = rets.std() * np.sqrt(252)
        sharpe = excess.mean() / excess.std() * np.sqrt(252) if excess.std() > 0 else np.nan

        downside = np.sqrt((excess.clip(upper=0) ** 2).mean())
        sortino = excess.mean() / downside * np.sqrt(252) if downside > 0 else np.nan

        drawdown = self.drawdown_series(equity_curve)
        max_dd = drawdown.min()
        calmar = cagr / abs(max_dd) if max_dd != 0 else np.nan

        metrics = {
            "CAGR": cagr,
            "Ann. Volatility": ann_vol,
            "Sharpe": sharpe,
            "Sortino": sortino,
            "Max Drawdown": max_dd,
            "Drop From Peak": drawdown.iloc[-1],
            "Calmar": calmar,
        }

        if benchmark_curve is not None:
            b_rets = benchmark_curve.pct_change().dropna()
            aligned = pd.concat([rets, b_rets], axis=1, join="inner")
            aligned.columns = ["strategy", "benchmark"]
            active = aligned["strategy"] - aligned["benchmark"]
            info_ratio = (active.mean() / active.std() * np.sqrt(252)
                          if active.std() > 0 else np.nan)
            metrics["Information Ratio"] = info_ratio

        return metrics

    def rolling_sharpe(self, equity_curve: pd.Series, window: int = 126) -> pd.Series:
        rets = equity_curve.pct_change().dropna()
        excess = rets - self.daily_risk_free(rets.index)
        return excess.rolling(window).mean() / excess.rolling(window).std() * np.sqrt(252)

    def drawdown_series(self, equity_curve: pd.Series) -> pd.Series:
        return equity_curve / equity_curve.cummax() - 1


# %% CELL 9 — Orchestration: Run the Full Pipeline
# -----------------------------------------------------------------------------
def run_pipeline(cfg: Config):
    pipeline = DataPipeline(cfg)
    cleaner = DataCleaner(cfg)
    factors = FactorEngine(cfg)
    constructor = PortfolioConstructor(cfg)
    bench = cfg.benchmark

    if cfg.universe_mode == "pit":
        membership = load_sp500_membership(cfg.membership_path)
        first = pd.Timestamp(cfg.start_date) - pd.Timedelta(days=cfg.history_buffer_days)
        last = pd.Timestamp(cfg.end_date)
        i0 = max(membership.index.searchsorted(first, side="right") - 1, 0)
        in_window = membership.iloc[i0:][membership.index[i0:] < last]
        candidates = sorted(set().union(*in_window.values))
        print(f"Point-in-time universe: {len(candidates)} tickers were S&P 500 members "
              f"at some point between {first.date()} and {last.date()}.")
        market = pipeline.get_market_data(candidates + [bench])
        raw_prices = market["prices"]
        benchmark_prices = raw_prices[bench].dropna()
        # Two views of the same prices. The factor scores tolerate short gaps, so
        # they see a panel filled over at most 5 days. The backtester gets the
        # unfilled quotes, so it can tell a quiet day from a stock that is gone.
        quotes = raw_prices.drop(columns=[bench])
        universe_prices = quotes.ffill(limit=5)
        volume = market["volume"].drop(columns=[bench]).reindex_like(universe_prices)
        selector = UniverseSelector(cfg, universe_prices, volume, membership, quotes.notna())
    else:
        market = pipeline.get_market_data()
        raw_prices = market["prices"]
        benchmark_prices = raw_prices[bench].dropna()
        universe_prices = quotes = cleaner.clean_prices(raw_prices.drop(columns=[bench]))
        selector = UniverseSelector(cfg, universe_prices)

    bt = Backtester(cfg, quotes)
    risk_free = pipeline.get_risk_free()
    decision_dates = [bt.formation_date] + list(bt.rebalance_dates())
    ever_eligible = sorted(set().union(*(selector.eligible(d) for d in decision_dates)))
    print(f"{len(ever_eligible)} distinct stocks are investable at some rebalance.")

    E = selector.eligible
    edgar = None
    if cfg.fundamentals_source == "edgar":
        edgar = EdgarFundamentals(cfg, market["close"].ffill(limit=5), market["splits"])
        edgar.load(ever_eligible)

        def fundamentals_at(d):
            return edgar.as_of(d, E(d))
        fundamentals = None
    else:
        if cfg.universe_mode == "pit":
            fundamentals = pipeline.get_fundamentals(
                ever_eligible, cache_path=cfg.fundamentals_cache_path.replace(".csv", "_pit.csv"))
        else:
            fundamentals = pipeline.get_fundamentals()
        fundamentals = fundamentals.reindex(universe_prices.columns)

        def fundamentals_at(d):
            return fundamentals.reindex(E(d))

    def px(d):
        return universe_prices[E(d)]

    def value_scores(d):
        return factors.value_score(fundamentals_at(d))

    def quality_scores(d):
        return factors.quality_score(fundamentals_at(d))

    results = {}

    # --- Equal Weight ---
    results["Equal Weight"] = bt.run(lambda d: constructor.equal_weight(E(d)), "Equal Weight")

    # --- Momentum ---
    results["Momentum"] = bt.run(
        lambda d: constructor.factor_weighted(factors.momentum_score(px(d), d)), "Momentum",
        track_pnl=True)

    # --- Low Volatility ---
    results["Min Volatility"] = bt.run(
        lambda d: constructor.factor_weighted(factors.low_vol_score(px(d), d)), "Min Volatility")

    # --- Value / Quality (fundamentals as known on each date, ranked within that date's universe) ---
    results["Value"] = bt.run(lambda d: constructor.factor_weighted(value_scores(d)), "Value")
    results["Quality"] = bt.run(lambda d: constructor.factor_weighted(quality_scores(d)), "Quality")

    # --- Multi-Factor blend ---
    def multi_factor_weights(d):
        prices_d = px(d)
        combined = factors.multi_factor_score(
            factors.momentum_score(prices_d, d), factors.low_vol_score(prices_d, d),
            value_scores(d), quality_scores(d))
        return constructor.factor_weighted(combined)

    results["Multi-Factor"] = bt.run(multi_factor_weights, "Multi-Factor")

    # --- Minimum Variance (optimized) ---
    min_names = int(np.ceil(1.0 / cfg.max_weight))

    def min_var_weights(d):
        hist = (px(d).loc[:d].pct_change(fill_method=None)
                .tail(cfg.vol_lookback).dropna(axis=1, how="any"))
        if len(hist) < 60 or hist.shape[1] < min_names:
            return constructor.equal_weight(E(d))
        return constructor.min_variance(hist)

    results["Minimum Variance (Optimized)"] = bt.run(min_var_weights, "Minimum Variance (Optimized)")

    # --- Benchmark equity curve (buy & hold SPY) ---
    # Bought at the same close as every strategy, so all curves start at $1 on the
    # formation date and share the same first day of returns.
    bench_curve = buy_and_hold(benchmark_prices, bt.curve_index)

    universe_log = [[str(d.date()), *selector.coverage_log[d]]
                    for d in sorted(selector.coverage_log)]
    fundamentals_log = ([[str(d.date()), *edgar.coverage_log[d]] for d in sorted(edgar.coverage_log)]
                        if edgar else [])
    last_decision = decision_dates[-1]
    latest_fundamentals = fundamentals_at(last_decision).copy()
    latest_fundamentals.index.name = "ticker"

    return {
        "results": results,
        "benchmark_curve": bench_curve,
        "universe_prices": universe_prices,
        "fundamentals": fundamentals,
        "universe_mode": cfg.universe_mode,
        "universe_log": universe_log,
        "fundamentals_source": cfg.fundamentals_source,
        "fundamentals_log": fundamentals_log,
        "latest_fundamentals": latest_fundamentals,
        "latest_decision_date": last_decision,
        "risk_free": risk_free,
        "backtester": bt,
        "sic_codes": edgar.sic_codes if edgar else (lambda tickers: {}),
    }



# %% CELL 17 — Fama-French Factor Regression (Alpha / Beta Attribution)
# -----------------------------------------------------------------------------
"""
!pip install -q pandas-datareader statsmodels
"""
try:
    import statsmodels.api as sm
except ImportError:
    sm = None

try:
    import pandas_datareader.data as pdr
except ImportError:
    pdr = None


class FamaFrenchAnalytics:
    """
    Pulls Fama-French factor returns from Kenneth French's data library and
    regresses each strategy's monthly excess return on them to report
    annualized alpha, factor betas, t-stats, and R-squared.

    FF3: Mkt-RF, SMB, HML
    FF5: Mkt-RF, SMB, HML, RMW, CMA
    """

    FF3_DATASET = "F-F_Research_Data_Factors"
    FF5_DATASET = "F-F_Research_Data_5_Factors_2x3"

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def get_factors(self, model: str = "FF5") -> pd.DataFrame:
        """Returns monthly factor data (decimal, not %) with columns like
        ['Mkt-RF','SMB','HML','RMW','CMA','RF'], indexed by month-end date."""
        if pdr is None:
            raise ImportError(
                "pandas_datareader is required: `pip install pandas-datareader`"
            )
        dataset = self.FF5_DATASET if model == "FF5" else self.FF3_DATASET
        try:
            raw = pdr.DataReader(dataset, "famafrench",
                                  start=self.cfg.start_date, end=self.cfg.end_date)[0]
        except Exception as e:
            raise RuntimeError(
                f"Failed to pull Fama-French data ({dataset}) from Kenneth "
                f"French's library: {e}"
            ) from e
        factors = raw / 100.0  # French's files are in percent
        factors.index = factors.index.to_timestamp(how="end")
        return factors

    def regress(self, equity_curve: pd.Series, factors: pd.DataFrame) -> dict:
        """
        Resamples the strategy's equity curve to monthly returns, aligns with
        factor data, and runs OLS: (R_p - RF) = alpha + sum(beta_i * factor_i).
        """
        if sm is None:
            raise ImportError(
                "statsmodels is required: `pip install statsmodels`"
            )
        monthly_rets = month_end_values(equity_curve).pct_change().dropna()
        monthly_rets.index = monthly_rets.index.to_period("M").to_timestamp(how="end")

        aligned = factors.join(monthly_rets.rename("strategy"), how="inner").dropna()
        if len(aligned) < 12:
            return {"error": "Not enough overlapping monthly observations to regress."}

        y = aligned["strategy"] - aligned["RF"]
        factor_cols = [c for c in aligned.columns if c not in ("strategy", "RF")]
        X = sm.add_constant(aligned[factor_cols])

        model = sm.OLS(y, X).fit()

        result = {
            "Annualized Alpha": model.params["const"] * 12,
            "Alpha t-stat": model.tvalues["const"],
            "R-squared": model.rsquared,
            "N Observations": int(model.nobs),
        }
        for col in factor_cols:
            result[f"Beta ({col})"] = model.params[col]
            result[f"t-stat ({col})"] = model.tvalues[col]
        return result

    def run_all(self, results: dict, model: str = "FF5") -> pd.DataFrame:
        """Runs the regression for every strategy in `results` and returns a
        tidy summary table."""
        factors = self.get_factors(model)
        rows = []
        for name, res in results.items():
            r = self.regress(res["equity_curve"], factors)
            r["Strategy"] = name
            rows.append(r)
        return pd.DataFrame(rows).set_index("Strategy")


BENCHMARK_ROW = "SPY (Benchmark)"
SIGNIFICANCE_T = 2.0   # |t| at or above this is called statistically significant


def significant_alphas(ff_df: Optional[pd.DataFrame]) -> Optional[list]:
    """Strategies with a significantly POSITIVE alpha; None if alpha wasn't measured."""
    if ff_df is None or ff_df.empty or "Alpha t-stat" not in ff_df:
        return None
    return list(ff_df.index[ff_df["Alpha t-stat"] >= SIGNIFICANCE_T])


def build_takeaway(report_df: pd.DataFrame, ff_df: Optional[pd.DataFrame], start_date: str) -> str:
    """One plain sentence with the main finding, written from the numbers.
    Both tables are indexed by strategy name; report_df also has the SPY row."""
    spy = report_df.loc[BENCHMARK_ROW, "CAGR"]
    strategies = report_df.drop(index=BENCHMARK_ROW)
    best = strategies["CAGR"].idxmax()
    cagr, worst, now = strategies.loc[best, ["CAGR", "Max Drawdown", "Drop From Peak"]]
    year = start_date[:4]

    if cagr > spy:
        text = f"{best} returned the most since {year} ({cagr:.1%} a year vs. {spy:.1%} for SPY)"
        joiner = "but"
    else:
        text = (f"No strategy beat SPY since {year}: the closest, {best}, returned {cagr:.1%} a year "
                f"vs. {spy:.1%}")
        joiner = "and"
    if now <= -0.10:
        text += f", {joiner} it is now {-now:.0%} below its peak"
    else:
        text += f", {joiner} it fell as much as {-worst:.0%} along the way"

    winners = significant_alphas(ff_df)
    n = len(strategies)
    if winners is None:
        text += "; whether any strategy has a real edge was not tested in this snapshot."
    elif not winners:
        text += f", and none of the {n} strategies shows an edge that can be told apart from luck."
    else:
        text += (f", and only {len(winners)} of {n} strategies ({', '.join(winners)}) "
                 f"{'shows' if len(winners) == 1 else 'show'} a statistically significant edge.")
    return text


def generate_investment_memo(report_df: pd.DataFrame, ff_df: Optional[pd.DataFrame] = None) -> str:
    best_sharpe = report_df["Sharpe"].idxmax()
    best_row = report_df.loc[best_sharpe]

    if CFG.universe_mode == "pit":
        universe_risk = (
            f"- The universe is point-in-time: each month, the {CFG.pit_top_n} most-traded\n"
            "  stocks that were in the S&P 500 on that date. Free price data is missing\n"
            "  for some former members (mostly acquired or delisted companies), and the\n"
            "  gap is widest in the early years, so some survivorship bias remains.")
        universe_next = ("- Fill price gaps for delisted members (e.g. CRSP / Norgate) to remove\n"
                         "  the remaining survivorship bias.")
    else:
        universe_risk = (
            "- The universe (~30 large-cap names) is not survivorship-bias-free; expanding\n"
            "  to full historical S&P 500 membership would materially change results.")
        universe_next = "- Full historical index membership to remove survivorship bias."

    if CFG.fundamentals_source == "edgar":
        fundamentals_risk = (
            "- Value and Quality use point-in-time SEC EDGAR filings (only figures filed\n"
            "  by each rebalance date), based on the latest annual report. A few\n"
            "  companies (e.g. some multi-class issuers) lack usable share counts and\n"
            "  get no Value score.")
        fundamentals_next = "- Quarterly (trailing-twelve-month) fundamentals instead of annual figures."
    else:
        fundamentals_risk = (
            "- Fundamentals are a current-day snapshot (yfinance), not point-in-time,\n"
            "  which introduces look-ahead bias versus a production-grade backtest.")
        fundamentals_next = "- Point-in-time fundamentals (FMP / SEC EDGAR) to remove look-ahead bias."

    import textwrap
    takeaway = textwrap.fill(build_takeaway(report_df, ff_df, CFG.start_date), 88)

    memo = f"""
INVESTMENT MEMO — SMART BETA ETF RESEARCH SUMMARY
==================================================

Strategy Overview
------------------
This research evaluates six systematic (smart beta) portfolio construction
methodologies — Equal Weight, Momentum, Minimum Volatility, Value, Quality,
and a blended Multi-Factor approach — alongside an optimized Minimum Variance
portfolio, benchmarked against SPY over {CFG.start_date} to {CFG.end_date}.

Headline Result
---------------
{takeaway}

The highest Sharpe ratio belongs to {best_sharpe} ({best_row['Sharpe']:.2f}): {best_row['CAGR']:.1%} a year, with a
worst drop of {best_row['Max Drawdown']:.1%} and a current drop from peak of {best_row['Drop From Peak']:.1%}.
With seven strategies tested, the best one is partly the luckiest one.

Risks & Limitations
--------------------
{fundamentals_risk}
{universe_risk}
- Transaction cost assumptions ({CFG.transaction_cost_bps} bps per unit
  turnover) are simplified and do not model market impact or bid-ask spread
  dynamics for less liquid names.
- Factor definitions are standard academic proxies; crowding and factor decay
  are real risks for any of these strategies deployed at scale.

Future Improvements
--------------------
{fundamentals_next}
{universe_next}
- Sector constraints (positions are capped at 10%, but sector weights are not).
- Regime-aware dynamic factor allocation.

For a plain-language walkthrough of how this dashboard works, where the data comes from,
and what each performance metric means, see the "How It Works" tab.
"""
    return memo


def generate_education_content() -> str:
    """
    Plain-language explainer of how the dashboard works, where the data comes
    from, what each strategy does, and what the performance metrics mean.
    Written once here so it can be reused both as printed output (Colab/CLI)
    and rendered as a dashboard tab (via dcc.Markdown in dash_app.py).
    """
    universe_list = ", ".join(CFG.universe)
    if CFG.fundamentals_source == "edgar":
        fundamentals_line = (
            "- **Fundamentals** — net income, revenue, equity, liabilities and share counts from\n"
            "  companies' own SEC filings (EDGAR). Each month only uses filings that had already\n"
            "  been published by that date, so the backtest never \"knows\" a number early.")
    else:
        fundamentals_line = (
            "- **Fundamentals** — company financial ratios (like P/E ratio and profitability), also from\n"
            "  Yahoo Finance, captured as a single snapshot in time.")
    if CFG.universe_mode == "pit":
        universe_section = f"""## Which Stocks Are Eligible?

The universe is rebuilt every month using **only information available on that date**:

1. Start from the companies that were in the **S&P 500 on that date** — not today's list.
   Historical membership comes from a maintained public record of every index change since
   1996 (github.com/fja05680/sp500).
2. Keep the ones with enough price history for the factor calculations (about 13 months).
3. Rank them by **average daily dollar volume over the prior 3 months** and keep the
   **{CFG.pit_top_n} most-traded**. That's the investable universe for the month.

Why this matters: an earlier version of this project used a fixed list of 30 companies chosen
in 2026 (Apple, Microsoft, NVIDIA and other names we now know became huge winners). That
quietly bakes hindsight into every backtest. The Performance tab shows both versions side by
side so you can see how much that bias inflated the results.

**Remaining limitation:** free price data isn't available for some former index members —
mostly companies that were acquired or delisted, and mostly in the early years. Those can't be
selected, so some survivorship bias remains. Yahoo also tends to delete a company's whole history
once it is gone, so past results can shift a little from one refresh to the next."""
        n_equal = CFG.pit_top_n
    else:
        universe_section = f"""## Why These Specific Stocks?

The universe is a fixed list of {len(CFG.universe)} large, liquid, well-known U.S. companies:
{universe_list}.

These weren't picked to make any one strategy look good — they were chosen because they're
large-cap S&P 500 members with long, complete price histories and reliable data on Yahoo
Finance, which keeps the demo fast and avoids constant missing-data errors. It is **not** the
full S&P 500, and it is **not adjusted for survivorship bias** — every company on this list
still exists and is still doing fine today, which flatters every strategy's results somewhat
(a real-world backtest would also need to include companies that got delisted, went bankrupt,
or were acquired along the way). See the Investment Memo tab for more on this limitation."""
        n_equal = len(CFG.universe)
    return f"""
## What This Dashboard Does

This project builds six different rule-based ("smart beta") stock portfolios and compares
them against SPY, an ETF that tracks the S&P 500. Instead of picking stocks by hand, each
portfolio follows a fixed, repeatable rule — like "hold the stocks with the strongest recent
price gains" — and gets automatically re-evaluated and rebalanced once a month across the
full history from {CFG.start_date} to {CFG.end_date}.

## Where the Data Comes From

- **Prices** — daily stock prices, pulled from Yahoo Finance.
{fundamentals_line}
- **Fama-French factors** — a well-known academic dataset (from Dartmouth's Kenneth French
  data library) used to check whether a strategy's returns are genuine skill or just a
  disguised bet on a known market factor.

{universe_section}

## How Each ETF Actually Decides Its Weights

Every factor strategy follows the same two-step recipe: **(1) score every stock, (2) keep only
the top {int(CFG.top_pct * 100)}% by score and size each position roughly in proportion to how
much better its score is than the rest of that top group, with no single stock above
{int(CFG.max_position_weight * 100)}%.** A stock that doesn't make the cut gets a 0% weight that month. Here's exactly what goes into each score:

- **Momentum score** — each stock's total return over the trailing 12 months, *skipping the
  most recent month* (a standard academic adjustment, since very recent moves tend to reverse
  short-term). Stocks with the strongest 12-month run get the biggest slices.
- **Value score** — an average of two ratios: **earnings yield** (1 ÷ P/E — how much profit
  you get per dollar of stock price) and **book yield** (1 ÷ P/B — how much accounting net
  worth you get per dollar of stock price). Higher earnings/book relative to price = "cheaper"
  = bigger slice.
- **Quality score** — an average of three signals: **Return on Equity** (how efficiently the
  company turns shareholder capital into profit), **profit margin** (how much of revenue
  becomes actual profit), and **debt-to-equity, inverted** (less debt scores higher). Companies
  that are profitable, efficient, and not over-leveraged get bigger slices.
- **Minimum Volatility score** — each stock's trailing 12-month return volatility (day-to-day
  choppiness), inverted so calmer stocks score higher. Note this is a *simple factor tilt*
  (rank-and-weight by low volatility), which is different from the next one.
- **Multi-Factor score** — the plain average of the Momentum, Low-Volatility, Value, and
  Quality scores above, all put on the same scale first (see "z-scores" below) so no single
  factor accidentally dominates just because its raw numbers are bigger.
- **Minimum Variance (Optimized)** — this one doesn't use a "score" at all. It feeds the last
  year of daily returns into a mathematical optimizer that directly searches for the specific
  combination of position sizes that minimizes the *portfolio's* overall volatility (not each
  stock's individual volatility) — including how the stocks move together, not just how much
  each one moves alone. A cap of {int(CFG.max_weight * 100)}% per stock keeps it from just
  dumping everything into one or two names.
- **Equal Weight** — no scoring at all; every stock simply gets 1 ÷ {n_equal} of the
  portfolio, rebalanced back to equal shares every month.

**A technical note on "scores":** raw numbers like P/E or ROE aren't directly comparable to
each other (a P/E of 20 and an ROE of 20% mean very different things), so every score is first
converted to a **z-score** — basically "how many standard deviations above or below the
group's average is this stock on this measure" — before stocks are ranked or blended together.

## How the Backtest Works

Each strategy is simulated month by month: at the close of the last trading day of each month,
the portfolio is recalculated using only data available up to that point, and the new weights
start earning returns the next trading day. Between rebalances nothing is traded, so the
weights **drift**: a stock that doubles becomes a bigger share of the portfolio. At the next
month-end the strategy trades from those drifted weights back to its new targets, and pays
{CFG.transaction_cost_bps:g} basis points ({CFG.transaction_cost_bps / 100:g}%) on the share of the portfolio replaced.
That cost is a simplification: it ignores market impact and taxes.

**When a holding stops trading:** free price data simply ends, without saying why. If the stock
had already fallen more than {CFG.delisting_distress_drop:.0%} from its high of the last three months, it is treated as a
failure and written down a further {-CFG.delisting_distress_return:.0%}. Otherwise it is treated as a takeover and cashed
out at the last price. The money then sits in cash until the next month-end.

## What the Numbers Mean

- **CAGR** — the average annual growth rate, smoothed over the whole period.
- **Volatility** — how much the portfolio's value swings up and down; higher means bumpier.
- **Sharpe Ratio** — return above the T-bill rate, per unit of risk taken; higher is generally
  better. The T-bill rate changes month by month, as it did in reality.
- **Sortino Ratio** — like Sharpe, but risk only counts days that fell short of the T-bill rate.
- **Max Drawdown** — the worst peak-to-trough loss the portfolio experienced.
- **Drop From Peak** — how far below its highest value the portfolio is right now.
- **Calmar Ratio** — annual return divided by the worst drawdown; a "return per unit of pain"
  measure.
- **Information Ratio** — how consistently a strategy beat SPY, adjusted for how much it
  deviated from SPY to do so.
- **Alpha** — the return a strategy earned that *can't* be explained by broad market
  movements or known factors; the "extra credit," positive or negative.
- **Beta** — how sensitive a strategy is to a given factor (e.g., a Beta of 1.2 on the market
  factor means it tends to move about 20% more than the market in either direction).

## Does This Data Update Automatically?

Yes — **once a month.** Live-pulling from Yahoo Finance on every visit would be slow and risk
rate limits, so the full backtest runs on a schedule instead: on the 3rd of each month, GitHub
Actions rebuilds the data through the last completed month, runs a set of sanity checks, and only
then publishes it here. If a check fails, the site keeps the previous month's data. The "Data
refreshed" badge at the top of the page shows when the current snapshot was generated.

## Important Caveats

This is a research prototype, not investment advice. Fundamentals come from annual SEC filings
(not quarterly), free price data is missing some delisted companies, and trading costs are
simplified. See the Investment Memo tab for the full list of
limitations and possible next steps.
"""


def main():
    print("Running Smart Beta ETF Builder pipeline ...")
    pipeline_output = run_pipeline(CFG)
    print("Pipeline complete.")


    # %% CELL 10 — Performance Report Table
    # -----------------------------------------------------------------------------
    analytics = PerformanceAnalytics(CFG, pipeline_output["risk_free"])
    report_rows = []

    for name, res in pipeline_output["results"].items():
        m = analytics.compute_metrics(res["equity_curve"], pipeline_output["benchmark_curve"])
        m["Strategy"] = name
        m["Avg Turnover"] = average_turnover(res["turnover_history"])
        report_rows.append(m)

    bench_metrics = analytics.compute_metrics(pipeline_output["benchmark_curve"])
    bench_metrics["Strategy"] = "SPY (Benchmark)"
    bench_metrics["Avg Turnover"] = 0.0
    report_rows.append(bench_metrics)

    report_df = pd.DataFrame(report_rows).set_index("Strategy")
    report_df = report_df[["CAGR", "Ann. Volatility", "Sharpe", "Sortino",
                            "Max Drawdown", "Drop From Peak", "Calmar", "Information Ratio", "Avg Turnover"]]

    print("\n===== RISK / PERFORMANCE DASHBOARD =====\n")
    print(report_df.round(4))

    # --- Fama-French factor attribution (alpha/beta vs Mkt-RF, SMB, HML, RMW, CMA) ---
    ff_df = pd.DataFrame()
    try:
        ff = FamaFrenchAnalytics(CFG)
        ff_df = ff.run_all(pipeline_output["results"], model="FF5")
        print("\n===== FAMA-FRENCH 5-FACTOR ATTRIBUTION =====\n")
        print(ff_df.round(4))
    except Exception as e:
        print(f"\n[warn] Fama-French regression skipped: {e}")


    # %% CELL 11 — Visualization: Equity Curves
    # -----------------------------------------------------------------------------
    fig, ax = plt.subplots()
    for name, res in pipeline_output["results"].items():
        ax.plot(res["equity_curve"], label=name, linewidth=1.6)
    ax.plot(pipeline_output["benchmark_curve"], label="SPY (Benchmark)",
            color="black", linewidth=2.2, linestyle="--")
    ax.set_title("Smart Beta Strategies vs. SPY — Growth of $1")
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend(loc="upper left", fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.1f"))
    plt.tight_layout()
    plt.savefig("/tmp/equity_curve.png", dpi=150)
    plt.show()


    # %% CELL 12 — Visualization: Drawdown Chart
    # -----------------------------------------------------------------------------
    fig, ax = plt.subplots()
    for name, res in pipeline_output["results"].items():
        dd = analytics.drawdown_series(res["equity_curve"])
        ax.plot(dd, label=name, linewidth=1.4)
    bench_dd = analytics.drawdown_series(pipeline_output["benchmark_curve"])
    ax.plot(bench_dd, label="SPY (Benchmark)", color="black", linewidth=2.0, linestyle="--")
    ax.fill_between(bench_dd.index, bench_dd.values, 0, color="black", alpha=0.05)
    ax.set_title("Drawdown: Smart Beta Strategies vs. SPY")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend(loc="lower left", fontsize=9)
    plt.tight_layout()
    plt.savefig("/tmp/drawdown.png", dpi=150)
    plt.show()


    # %% CELL 13 — Visualization: Rolling Sharpe Ratio
    # -----------------------------------------------------------------------------
    fig, ax = plt.subplots()
    for name, res in pipeline_output["results"].items():
        rs = analytics.rolling_sharpe(res["equity_curve"])
        ax.plot(rs, label=name, linewidth=1.3)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_title("Rolling 6-Month Sharpe Ratio")
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig("/tmp/rolling_sharpe.png", dpi=150)
    plt.show()


    # %% CELL 14 — Visualization: Current Allocation (Multi-Factor Portfolio)
    # -----------------------------------------------------------------------------
    mf_weights_history = pipeline_output["results"]["Multi-Factor"]["weight_history"]
    latest_date = max(mf_weights_history.keys())
    latest_weights = mf_weights_history[latest_date].sort_values(ascending=False)
    latest_weights = latest_weights[latest_weights > 0.001]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(latest_weights, labels=latest_weights.index, autopct="%1.1f%%",
           startangle=90, textprops={"fontsize": 8})
    ax.set_title(f"Multi-Factor ETF Allocation as of {latest_date.date()}")
    plt.tight_layout()
    plt.savefig("/tmp/allocation_pie.png", dpi=150)
    plt.show()


    # %% CELL 15 — Visualization: Correlation Matrix
    # -----------------------------------------------------------------------------
    curves = {name: res["equity_curve"].pct_change() for name, res in pipeline_output["results"].items()}
    curves["SPY"] = pipeline_output["benchmark_curve"].pct_change()
    corr_df = pd.DataFrame(curves).dropna()
    corr_matrix = corr_df.corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, ax=ax, cbar_kws={"label": "Correlation"})
    ax.set_title("Strategy Return Correlation Matrix")
    plt.tight_layout()
    plt.savefig("/tmp/correlation_matrix.png", dpi=150)
    plt.show()


    # %% CELL 16 — Investment Memo (Auto-Populated Template)
    # -----------------------------------------------------------------------------
    memo_text = generate_investment_memo(report_df, ff_df)
    print(memo_text)

    with open("/tmp/investment_memo.txt", "w") as f:
        f.write(memo_text)

    print("\nSaved charts and memo to /tmp/. Copy these into results/charts/ "
          "and results/performance_report.pdf for your GitHub repo.")


if __name__ == "__main__":
    main()
