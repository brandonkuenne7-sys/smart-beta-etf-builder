"""
What went wrong: where the Momentum strategy's recent drop came from, and what a
simple risk limit would have changed.

Runs only during the monthly refresh (called by precompute_cache.py); the
dashboard displays the result.

The window ends at the deepest point of the last WINDOW_DAYS trading days and starts
at the peak it fell from. Each stock's contribution is the dollars it made or lost
in that window divided by the portfolio's value at the peak, so the contributions
plus trading costs add up exactly to the drop.

This is hindsight: the window is chosen because it was bad, and the limits are
tested on the same history that suggested them. To keep it honest, both limits are
round numbers set before looking at the result, and each is also run over the full
backtest, so what it would have cost in good times is shown next to what it saved.
"""

import pandas as pd

import smart_beta_etf_builder as sb

STRATEGY = "Momentum"
WINDOW_DAYS = 252
STOCK_CAP = 0.05
SECTOR_CAP = 0.30
UNCLASSIFIED = "Unclassified"

# Ken French's 12 industries by SIC code (the code each company files under at the
# SEC). Free and rule-based; not the same as the GICS sectors index providers sell.
INDUSTRIES = [
    ("Consumer staples", [(100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)]),
    ("Consumer durables", [(2500, 2519), (2590, 2599), (3630, 3659), (3710, 3711), (3714, 3714), (3716, 3716),
                           (3750, 3751), (3792, 3792), (3900, 3939), (3990, 3999)]),
    ("Manufacturing", [(2520, 2589), (2600, 2699), (2750, 2769), (3000, 3099), (3200, 3569), (3580, 3629),
                       (3700, 3709), (3712, 3713), (3715, 3715), (3717, 3749), (3752, 3791), (3793, 3799),
                       (3830, 3839), (3860, 3899)]),
    ("Energy", [(1200, 1399), (2900, 2999)]),
    ("Chemicals", [(2800, 2829), (2840, 2899)]),
    ("Technology", [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)]),
    ("Telecom", [(4800, 4899)]),
    ("Utilities", [(4900, 4949)]),
    ("Retail and wholesale", [(5000, 5999), (7200, 7299), (7600, 7699)]),
    ("Health care", [(2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099)]),
    ("Finance", [(6000, 6999)]),
]


def industry(sic) -> str:
    if not sic:
        return UNCLASSIFIED
    for name, ranges in INDUSTRIES:
        if any(lo <= int(sic) <= hi for lo, hi in ranges):
            return name
    return "Other"


def find_window(curve: pd.Series) -> tuple:
    """(peak, low): the deepest fall that ended in the last WINDOW_DAYS trading days."""
    dd = curve / curve.cummax() - 1
    low = dd.iloc[-WINDOW_DAYS:].idxmin()
    return curve.loc[:low].idxmax(), low


def contributions(result: dict, peak, low) -> tuple:
    """Per-stock contribution to the peak-to-low return, and that of trading costs."""
    value = result["equity_curve"].loc[peak]
    in_window = [day for date, day in result["pnl"].items() if peak < date <= low]
    gains = pd.concat(in_window).groupby(level=0).sum() / value
    # A rebalance happens after the close, so its cost lands on the next day's value.
    costs = result["costs"]
    cost = costs[(costs.index >= peak) & (costs.index < low)].sum() / value
    return gains.sort_values(), -float(cost)


def limit_weights(weights: pd.Series, stock_cap: float, sectors: dict | None = None,
                  sector_cap: float = 1.0) -> pd.Series:
    """Scale back anything over its limit and share the excess out, in proportion,
    among stocks still under both limits. Whatever can't be placed stays in cash.
    Unclassified stocks only face the single-stock cap."""
    w = weights.clip(upper=stock_cap).astype(float)
    sector = pd.Series({t: (sectors or {}).get(t, UNCLASSIFIED) for t in w.index})
    capped = (sector != UNCLASSIFIED) & (sector_cap < 1)

    def sector_scale(x):
        total = x.groupby(sector).transform("sum")
        return x.where(~capped | (total <= sector_cap), x * sector_cap / total)

    w = sector_scale(w)
    for _ in range(200):
        spare = weights.sum() - w.sum()
        room = w < stock_cap - 1e-12
        room &= ~capped | (w.groupby(sector).transform("sum") < sector_cap - 1e-12)
        if spare < 1e-9 or not room.any() or weights[room].sum() <= 0:
            break
        w = sector_scale((w + spare * weights.where(room, 0.0) / weights[room].sum()).clip(upper=stock_cap))
    return w


def summarize(curve: pd.Series, analytics, peak, low) -> dict:
    m = analytics.compute_metrics(curve)
    return {"cagr": float(m["CAGR"]), "volatility": float(m["Ann. Volatility"]), "sharpe": float(m["Sharpe"]),
            "worst": float(m["Max Drawdown"]), "window": float(curve.loc[low] / curve.loc[peak] - 1)}


def pct(x, digits=0):
    return f"{x:.{digits}%}"


def plain_read(out: dict) -> list:
    stocks, sectors = out["stocks"], out["sectors"]
    drop = out["drop"]
    losers = [s for s in stocks if s["contribution"] < 0]
    top3 = losers[:3]
    lines = [f"Momentum fell {pct(-drop)} between {out['peak']} and {out['low']}, while SPY moved "
             f"{out['spy']:+.0%}. It is now {pct(-out['now'])} below its peak."]
    if top3 and drop < 0:
        share = sum(s["contribution"] for s in top3) / drop
        lines.append(f"The three biggest losers ({', '.join(s['ticker'] for s in top3)}) account for {pct(share)} of "
                     f"the drop. {len(losers)} of the {len(stocks)} stocks held along the way lost money.")
    worst = sectors[0]
    if worst["contribution"] < 0 and drop < 0:
        lines.append(f"By sector, {worst['sector']} accounts for {pct(worst['contribution'] / drop)} of the drop. "
                     f"It was {pct(worst['start_weight'])} of the portfolio on the last rebalance before the fall. "
                     f"The strategy caps single stocks at 10% but has no limit on a sector.")
    return lines


def limits_read(out: dict) -> list:
    base, lines = out["base"], []
    for v in out["limits"]:
        saved = v["window"] - base["window"]
        change = v["cagr"] - base["cagr"]
        effect = (f"would have made the drop {pct(-v['window'])} instead of {pct(-base['window'])}"
                  if abs(saved) >= 0.005 else f"would have changed almost nothing (still a {pct(-v['window'])} drop)")
        price = (f"{pct(abs(change), 1)} a year {'higher' if change > 0 else 'lower'}"
                 if abs(change) >= 0.0005 else "about the same")
        lines.append(f"{v['label']}: {effect}. Over the whole backtest, the return would have been {price}.")
    return lines


def build(cfg, pipeline_output: dict) -> dict:
    """The "drawdown_review" section of the cache."""
    result, bt = pipeline_output["results"][STRATEGY], pipeline_output["backtester"]
    curve, spy = result["equity_curve"], pipeline_output["benchmark_curve"]
    targets = result["weight_history"]
    peak, low = find_window(curve)
    if curve.loc[low] >= curve.loc[peak]:
        raise ValueError("Momentum has no drop to review in the last year")

    held = sorted(set().union(*(w.index for w in targets.values())))
    sectors = {t: industry(sic) for t, sic in pipeline_output["sic_codes"](held).items()}
    sectors = {t: sectors.get(t, UNCLASSIFIED) for t in held}
    start = targets[max(d for d in targets if d <= peak)]
    unknown = start[[sectors[t] == UNCLASSIFIED for t in start.index]].sum()
    if unknown > 0.5:   # a failed SEC lookup, not a finding
        raise ValueError(f"no industry code for {unknown:.0%} of the portfolio")

    gains, cost = contributions(result, peak, low)
    days = [d for d in curve.index if peak < d <= low]
    # Average weight over the window, using the target in force on each day.
    in_force = pd.DataFrame({d: targets[max(t for t in targets if t < d)] for d in days}).fillna(0.0)
    avg = in_force.mean(axis=1)

    stocks = [{"ticker": t, "sector": sectors[t], "contribution": float(c),
               "average_weight": float(avg.get(t, 0.0))} for t, c in gains.items()]
    by_sector = gains.groupby(sectors.get).sum().sort_values()
    start_sector = start.groupby(sectors.get).sum()
    sector_rows = [{"sector": s, "contribution": float(c), "start_weight": float(start_sector.get(s, 0.0))}
                   for s, c in by_sector.items()]

    analytics = sb.PerformanceAnalytics(cfg, pipeline_output["risk_free"])
    limits, curves = [], {STRATEGY: curve}
    for label, sector_cap in [(f"No stock above {pct(STOCK_CAP)}", 1.0),
                              (f"No sector above {pct(SECTOR_CAP)}", SECTOR_CAP)]:
        stock_cap = STOCK_CAP if sector_cap == 1.0 else cfg.max_position_weight
        run = bt.run(lambda d: limit_weights(targets[d], stock_cap, sectors, sector_cap), label)
        curves[label] = run["equity_curve"]
        limits.append({"label": label, **summarize(run["equity_curve"], analytics, peak, low),
                       "average_cash": float(1 - pd.Series(
                           {d: w.sum() for d, w in run["weight_history"].items()}).mean())})

    out = {
        "peak": str(peak.date()), "low": str(low.date()),
        "drop": float(curve.loc[low] / curve.loc[peak] - 1),
        "spy": float(spy.loc[low] / spy.loc[peak] - 1),
        "now": float(curve.iloc[-1] / curve.cummax().iloc[-1] - 1),
        "costs": cost, "stocks": stocks, "sectors": sector_rows,
        "base": summarize(curve, analytics, peak, low), "limits": limits,
        # Growth of $1 from the peak to today, for the chart.
        "curves": {name: [[str(d.date()), round(float(v), 4)]
                          for d, v in (c.loc[peak:] / c.loc[peak]).items()]
                   for name, c in {**curves, "SPY": spy}.items()},
    }
    out["read"], out["limits_read"] = plain_read(out), limits_read(out)
    return out
