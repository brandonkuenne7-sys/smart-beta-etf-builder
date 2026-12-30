"""
Manager X-Ray: what does a real fund's return record say about the fund?

Runs only during the monthly refresh (called by precompute_cache.py). Everything
the dashboard shows, sentences and questions included, is worked out here and
saved in the cache, so the live server just displays it.

Method
  - Total returns after fund expenses (adjusted prices), before any sales load or tax.
  - Monthly returns above T-bills are regressed on six factors: the five Fama-French
    factors plus momentum. Alpha is the average return the six factors don't explain.
  - The 95% ranges use Newey-West standard errors, which allow for results in
    neighboring months being related.
  - Exposures over time are the same regression on rolling 36-month windows.
"""

import dataclasses

import numpy as np
import pandas as pd

import smart_beta_etf_builder as sb

START = "2000-01-01"          # or the fund's first month, if later
ROLLING_MONTHS = 36
ROLLING_STEP = 3              # one point per quarter keeps the cache small
NEWEY_WEST_LAGS = 3
MIN_MONTHS = 60
BIG_SHIFT = 0.25              # a change in exposure worth asking about

FUNDS = {
    "MTUM": ("iShares MSCI USA Momentum Factor ETF", "index"),
    "QUAL": ("iShares MSCI USA Quality Factor ETF", "index"),
    "USMV": ("iShares MSCI USA Min Vol Factor ETF", "index"),
    "VLUE": ("iShares MSCI USA Value Factor ETF", "index"),
    "RSP": ("Invesco S&P 500 Equal Weight ETF", "index"),
    "FCNTX": ("Fidelity Contrafund", "active"),
    "FMAGX": ("Fidelity Magellan Fund", "active"),
    "AGTHX": ("American Funds Growth Fund of America (A shares)", "active"),
    "DODGX": ("Dodge & Cox Stock Fund", "active"),
    "VWNFX": ("Vanguard Windsor II Fund", "active"),
}
MATCHES = {"Momentum": "MTUM", "Quality": "QUAL", "Min Volatility": "USMV", "Value": "VLUE"}

FACTOR_NAMES = {"Mkt-RF": "Market", "SMB": "Small companies", "HML": "Value",
                "RMW": "Profitability", "CMA": "Cautious investment", "Mom": "Momentum"}
STYLES = [f for f in FACTOR_NAMES if f != "Mkt-RF"]
TILTS = {   # what a positive / negative exposure means
    "SMB": ("smaller companies", "very large companies"),
    "HML": ("cheap (value) stocks", "expensive (growth) stocks"),
    "RMW": ("highly profitable companies", "less profitable companies"),
    "CMA": ("companies that invest cautiously", "companies that invest aggressively"),
    "Mom": ("recent winners", "recent losers"),
}


# ---- numbers -------------------------------------------------------------------

def get_factors(cfg) -> pd.DataFrame:
    """Monthly five factors + momentum + T-bill return (decimals), by month."""
    five = sb.FamaFrenchAnalytics(cfg).get_factors("FF5")
    five.index = five.index.to_period("M")
    mom = sb.pdr.DataReader("F-F_Momentum_Factor", "famafrench",
                            start=cfg.start_date, end=cfg.end_date)[0].iloc[:, 0]
    mom = mom.where(mom > -99) / 100.0        # the library marks missing months as -99.99
    return five.join(mom.rename("Mom"), how="inner").dropna()[list(FACTOR_NAMES) + ["RF"]]


def monthly_returns(curve: pd.Series, end_date: str) -> pd.Series:
    """Complete calendar months only, indexed by month."""
    m = sb.month_end_values(curve)
    m.index = m.index.to_period("M")
    return m.pct_change().dropna().loc[lambda r: r.index < pd.Period(end_date, "M")]


def factor_regression(returns: pd.Series, factors: pd.DataFrame) -> dict:
    data = factors.join(returns.rename("r"), how="inner").dropna()
    X = sb.sm.add_constant(data[list(FACTOR_NAMES)])
    fit = sb.sm.OLS(data["r"] - data["RF"], X).fit(
        cov_type="HAC", cov_kwds={"maxlags": NEWEY_WEST_LAGS, "use_correction": True}, use_t=True)
    ci = fit.conf_int(alpha=0.05)

    def estimate(name, scale=1):
        return {"value": float(fit.params[name] * scale), "low": float(ci.loc[name, 0] * scale),
                "high": float(ci.loc[name, 1] * scale), "t": float(fit.tvalues[name])}

    return {"alpha": estimate("const", 12), "betas": {f: estimate(f) for f in FACTOR_NAMES},
            "r_squared": float(fit.rsquared), "months": int(fit.nobs),
            "start": str(data.index[0]), "end": str(data.index[-1])}


def rolling_exposures(returns: pd.Series, factors: pd.DataFrame) -> list:
    """[[last month of window, beta, beta, ...], ...] in FACTOR_NAMES order."""
    data = factors.join(returns.rename("r"), how="inner").dropna()
    X = np.column_stack([np.ones(len(data)), data[list(FACTOR_NAMES)].to_numpy()])
    y = (data["r"] - data["RF"]).to_numpy()
    out = []
    for end in range(len(data), ROLLING_MONTHS - 1, -ROLLING_STEP):   # anchored on the latest month
        w = slice(end - ROLLING_MONTHS, end)
        betas = np.linalg.lstsq(X[w], y[w], rcond=None)[0][1:]
        out.append([str(data.index[end - 1])] + [round(float(b), 3) for b in betas])
    return out[::-1]


def biggest_shift(rolling: list) -> dict | None:
    """The style exposure that moved most between the first and last windows.
    None unless those two windows don't overlap."""
    if not rolling:
        return None
    first, last = rolling[0], rolling[-1]
    if (pd.Period(last[0], "M") - pd.Period(first[0], "M")).n < ROLLING_MONTHS:
        return None
    names = list(FACTOR_NAMES)
    f = max(STYLES, key=lambda s: abs(last[1 + names.index(s)] - first[1 + names.index(s)]))
    i = 1 + names.index(f)
    return {"factor": f, "from": first[i], "to": last[i], "first_end": first[0], "last_end": last[0]}


def drawdown_facts(curve: pd.Series, spy: pd.Series) -> dict:
    """Worst drop with its dates, SPY over the same dates, and the drop from peak today."""
    dd = curve / curve.cummax() - 1
    trough = dd.idxmin()
    peak = curve.loc[:trough].idxmax()
    return {"worst": float(dd.min()), "peak": str(peak.date()), "trough": str(trough.date()),
            "spy_same_dates": float(spy.loc[trough] / spy.loc[peak] - 1), "now": float(dd.iloc[-1])}


def annual_return(monthly: pd.Series) -> float:
    return float((1 + monthly).prod() ** (12 / len(monthly)) - 1)


def return_facts(prices: pd.Series, spy_prices: pd.Series, end_date: str) -> dict:
    both = pd.concat({"fund": prices, "spy": spy_prices}, axis=1).dropna()
    m = pd.concat({k: monthly_returns(both[k], end_date) for k in both}, axis=1).dropna()
    # Daily curves over exactly the months the returns cover.
    first_base = both.index[both.index.to_period("M") == m.index[0] - 1][-1]
    daily = both.loc[first_base:].loc[lambda d: d.index.to_period("M") <= m.index[-1]]
    growth = (1 + m).cumprod()
    ahead = None
    if len(m) >= 36:
        three_years = (1 + m).rolling(36).apply(np.prod, raw=True).dropna()
        ahead = float((three_years["fund"] > three_years["spy"]).mean())
    base = [str(m.index[0] - 1), 1.0, 1.0]
    return {
        "start": str(m.index[0]), "end": str(m.index[-1]), "months": len(m),
        "return": annual_return(m["fund"]), "spy_return": annual_return(m["spy"]),
        "tracking_error": float((m["fund"] - m["spy"]).std() * np.sqrt(12)),
        "ahead_3y": ahead,
        "drawdown": drawdown_facts(daily["fund"], daily["spy"]),
        "spy_drawdown": drawdown_facts(daily["spy"], daily["spy"]),
        "growth": [base] + [[str(d), round(float(a), 4), round(float(b), 4)]
                            for d, a, b in growth.itertuples()],
    }


# ---- words ------------------------------------------------------------------------

def pct(x, digits=1):
    return f"{x:.{digits}%}"


def signed(x, digits=1):
    return f"{x:+.{digits}%}"


def is_significant(e: dict) -> bool:
    """True when the 95% range leaves out zero."""
    return e["low"] > 0 or e["high"] < 0


def month_name(period: str) -> str:
    return pd.Period(period, "M").strftime("%B %Y")


def significant_tilts(betas: dict) -> list:
    """Style factors whose range leaves out zero, largest first."""
    return sorted((f for f in STYLES if is_significant(betas[f])), key=lambda f: -abs(betas[f]["value"]))


def describe_tilt(factor: str, value: float) -> str:
    return TILTS[factor][0 if value > 0 else 1]


def join_words(items: list) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def plain_read(ticker: str, facts: dict, reg: dict, shift: dict | None) -> list:
    dd, gap = facts["drawdown"], facts["return"] - facts["spy_return"]
    versus = ("about the same as" if abs(gap) < 0.0005 else
              f"{pct(abs(gap))} a year {'more' if gap > 0 else 'less'} than")
    out = [f"{ticker} returned {pct(facts['return'])} a year from {month_name(facts['start'])} to "
           f"{month_name(facts['end'])}, {versus} SPY. Its worst drop was {pct(-dd['worst'], 0)}, while SPY "
           f"moved {signed(dd['spy_same_dates'], 0)} over the same dates."]

    tilts = significant_tilts(reg["betas"])[:3]
    leaning = (f"It leans toward {join_words([describe_tilt(f, reg['betas'][f]['value']) for f in tilts])}."
               if tilts else "It has no style tilt that stands out from noise.")
    out.append(f"{leaning} Market exposure is {reg['betas']['Mkt-RF']['value']:.2f}, where 1.00 moves one for one "
               f"with the market. The six factors explain {pct(reg['r_squared'], 0)} of its monthly ups and downs.")

    a = reg["alpha"]
    span = f"{signed(a['value'])} a year, with a 95% range from {signed(a['low'])} to {signed(a['high'])}"
    if not is_significant(a):
        out.append(f"What is left over (alpha) is {span}. That range includes zero, so this record alone "
                   f"can't separate a real edge from luck.")
    elif a["value"] > 0:
        out.append(f"What is left over (alpha) is {span}. That is unlikely to be chance for a fund picked at "
                   f"random, but this one was picked because it is well known.")
    else:
        out.append(f"What is left over (alpha) is {span}. The fund trailed a mix of the same factors by "
                   f"more than chance easily explains. Fees are part of that gap; the factors have none.")

    if shift and abs(shift["to"] - shift["from"]) >= BIG_SHIFT:
        out.append(f"Its style has moved: {FACTOR_NAMES[shift['factor']].lower()} exposure went from "
                   f"{shift['from']:+.2f} (three years to {month_name(shift['first_end'])}) to "
                   f"{shift['to']:+.2f} (three years to {month_name(shift['last_end'])}).")
    elif shift:
        out.append("Its style exposures are similar in the first and last three years of the record.")
    return out


def analyst_questions(kind: str, facts: dict, reg: dict, shift: dict | None) -> list:
    """Exactly five questions, each tied to a number above."""
    dd, a, r2 = facts["drawdown"], reg["alpha"], reg["r_squared"]
    index = kind == "index"
    q = []

    if r2 >= 0.95:
        q.append(f"Six public factors explain {pct(r2, 0)} of your monthly moves. What does an investor get here "
                 f"that a cheap mix of index funds with the same tilts wouldn't provide?")
    else:
        q.append(f"About {pct(1 - r2, 0)} of your monthly moves aren't explained by six common factors. Where does "
                 f"that come from: stock choices, sector bets, cash, or holdings outside the US?")

    span = f"{signed(a['low'])} to {signed(a['high'])} a year"
    if not is_significant(a):
        q.append(f"Your alpha could be anywhere from {span}. "
                 + ("Fees aside, why should this index be expected to do better than its factor exposures?" if index else
                    "What evidence of skill can you show besides the return record?"))
    elif a["value"] > 0:
        q.append(f"Your alpha range is {span}. "
                 + ("Which part of the index rules produced it, and has it shrunk since the index launched?" if index else
                    "Which decisions produced it, how much came from a few positions, and can it be repeated at "
                    "today's fund size?"))
    else:
        q.append(f"Your alpha range is {span}, below zero throughout. How much of that is fees and trading "
                 f"costs, and what is the rest?")

    tilts = significant_tilts(reg["betas"])
    if shift and abs(shift["to"] - shift["from"]) >= BIG_SHIFT:
        q.append(f"Your {FACTOR_NAMES[shift['factor']].lower()} exposure moved from {shift['from']:+.2f} to "
                 f"{shift['to']:+.2f} between the first and last three years. "
                 + ("Is that the index rules working as intended, or a change in the rules?" if index else
                    "Was that a decision, a change of manager, or drift?"))
    elif tilts:
        f, b = tilts[0], reg["betas"][tilts[0]]["value"]
        q.append(f"Your largest style tilt is toward {describe_tilt(f, b)} ({b:+.2f}). Is that intended, and what "
                 f"happens to the fund if that style lags for five years?")
    else:
        q.append(f"No style tilt stands out, and tracking error against SPY is {pct(facts['tracking_error'])} a year. "
                 f"What are you being paid to do differently from the index?")

    q.append(f"The fund fell {pct(-dd['worst'], 0)} between {dd['peak']} and {dd['trough']}, while SPY moved "
             f"{signed(dd['spy_same_dates'], 0)}. "
             + ("Which holdings drove that, and do the index caps limit it from happening again?" if index else
                "What did you hold, what did you change afterwards, and what limits were in place?"))

    q.append(f"The fund was ahead of SPY in {pct(facts['ahead_3y'], 0)} of three-year periods. In what markets should we "
             f"expect you to lag, and what would tell us the approach has stopped working rather than fallen out "
             f"of favor?")
    return q


# ---- my strategy against the matching ETF --------------------------------------------

def compare(name: str, ticker: str, curve: pd.Series, etf: pd.Series, spy: pd.Series,
            factors: pd.DataFrame, end_date: str) -> dict:
    daily = pd.concat({"mine": curve, "etf": etf, "spy": spy}, axis=1).dropna()
    m = pd.concat({k: monthly_returns(daily[k], end_date) for k in daily}, axis=1).dropna()
    active = m[["mine", "etf"]].sub(m["spy"], axis=0)
    reg = {k: factor_regression(m[k], factors) for k in ("mine", "etf")}
    active_corr = float(active["mine"].corr(active["etf"]))

    likeness = ("They mostly make the same bet." if active_corr >= 0.7 else
                "They share part of the same bet." if active_corr >= 0.4 else
                "Despite the shared label, they are mostly different bets.")
    out = {"strategy": name, "etf": ticker, "start": str(m.index[0]), "end": str(m.index[-1]),
           "return": annual_return(m["mine"]), "etf_return": annual_return(m["etf"]),
           "spy_return": annual_return(m["spy"]),
           "worst": drawdown_facts(daily["mine"], daily["spy"])["worst"],
           "etf_worst": drawdown_facts(daily["etf"], daily["spy"])["worst"],
           "active_correlation": active_corr,
           "tracking_gap": float((m["mine"] - m["etf"]).std() * np.sqrt(12)),
           "regression": reg["mine"], "etf_regression": reg["etf"]}
    gap = max(STYLES, key=lambda f: abs(reg["mine"]["betas"][f]["value"] - reg["etf"]["betas"][f]["value"]))
    mine_b, etf_b = (reg[k]["betas"][gap]["value"] for k in ("mine", "etf"))
    out["read"] = (
        f"Since {month_name(out['start'])}, my {name} strategy returned {pct(out['return'])} a year with a worst "
        f"drop of {pct(-out['worst'], 0)}; {ticker} returned {pct(out['etf_return'])} with a worst drop of "
        f"{pct(-out['etf_worst'], 0)}. {likeness} Their returns relative to SPY have a correlation of "
        f"{active_corr:.2f}. The biggest difference in style is {FACTOR_NAMES[gap].lower()} exposure: "
        f"{mine_b:+.2f} for mine, {etf_b:+.2f} for {ticker}.")
    return out


# ---- everything together -----------------------------------------------------------------

def xray_fund(ticker: str, prices: pd.Series, spy: pd.Series, factors: pd.DataFrame, end_date: str) -> dict:
    name, kind = FUNDS[ticker]
    returns = monthly_returns(prices.dropna(), end_date)
    facts = return_facts(prices, spy, end_date)
    if facts["months"] < MIN_MONTHS:
        raise ValueError(f"only {facts['months']} months of history")
    reg = factor_regression(returns, factors)
    rolling = rolling_exposures(returns, factors)
    shift = biggest_shift(rolling)
    return {"name": name, "kind": kind, **facts, "regression": reg, "rolling": rolling,
            "read": plain_read(ticker, facts, reg, shift),
            "questions": analyst_questions(kind, facts, reg, shift)}


def build(cfg, results: dict) -> dict:
    """The "xray" section of the cache. `results` are the backtested strategies."""
    long_cfg = dataclasses.replace(cfg, start_date=START, history_buffer_days=15)   # reaches the December 1999 month-end
    prices = sb.DataPipeline(long_cfg).get_market_data(list(FUNDS) + [cfg.benchmark])["prices"]
    spy = prices[cfg.benchmark].dropna()
    factors = get_factors(long_cfg)

    funds = {}
    for t in FUNDS:
        try:
            funds[t] = xray_fund(t, prices[t], spy, factors, cfg.end_date)
        except Exception as e:
            print(f"  [warn] X-ray skipped for {t}: {e}")
    if not funds:
        raise RuntimeError("no fund could be analyzed")

    comparisons = []
    for strategy, t in MATCHES.items():
        if t in funds:
            comparisons.append(compare(strategy, t, results[strategy]["equity_curve"], prices[t], spy,
                                       factors, cfg.end_date))
    return {"factor_names": FACTOR_NAMES, "rolling_months": ROLLING_MONTHS,
            "funds": funds, "comparisons": comparisons}
