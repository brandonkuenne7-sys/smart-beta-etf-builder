"""
Sanity checks for a freshly generated pipeline_cache.json, run by the monthly
refresh workflow BEFORE anything is published. If any check fails, the
workflow stops, GitHub emails you, and the live site keeps last month's data.

Usage:
    python validate_cache.py NEW_CACHE.json [--previous OLD_CACHE.json]
"""

import argparse
import json
import math
import sys
from datetime import date, timedelta

EXPECTED_STRATEGIES = {
    "Equal Weight", "Momentum", "Min Volatility", "Value", "Quality",
    "Multi-Factor", "Minimum Variance (Optimized)",
}
MIN_TRADING_DAYS = 2000          # ~8 years; the backtest starts in 2015
MAX_STALENESS_DAYS = 10          # last price vs. the (exclusive) end date
SHARPE_RANGE = (-2.0, 4.0)       # anything outside this is almost certainly a data error
CAGR_RANGE = (-0.5, 1.0)
MIN_PRICE_COVERAGE = 0.80        # avg share of S&P 500 members with usable price data
MIN_FULL_UNIVERSE_SHARE = 0.95   # share of rebalances that fill the full top-N universe
MIN_FUNDAMENTALS_COVERAGE = 0.70 # avg share of each month's names with Value / Quality inputs


def _day(s: str) -> date:
    return date.fromisoformat(s[:10])


def _curve_stats(pairs):
    values = [v for _, v in pairs]
    rets = [b / a - 1 for a, b in zip(values, values[1:]) if a]
    n = len(rets)
    mean = sum(rets) / n
    sd = math.sqrt(sum((r - mean) ** 2 for r in rets) / (n - 1))
    sharpe = (mean / sd) * math.sqrt(252) if sd else float("nan")
    cagr = values[-1] / values[0]
    cagr = cagr ** (252 / n) - 1 if cagr > 0 else float("nan")
    return sharpe, cagr


def validate(cache: dict, previous: dict | None) -> list[str]:
    errors = []

    for key in ("results", "benchmark_curve", "ff_attribution", "end_date"):
        if key not in cache:
            errors.append(f"missing top-level key '{key}'")
    if errors:
        return errors

    if cache.get("synthetic"):
        errors.append("this cache was built from made-up data and must never be published")

    end = _day(cache["end_date"])

    names = set(cache["results"])
    if names != EXPECTED_STRATEGIES:
        errors.append(f"strategy set changed: missing {sorted(EXPECTED_STRATEGIES - names)}, "
                      f"unexpected {sorted(names - EXPECTED_STRATEGIES)}")

    curves = {name: res.get("equity_curve", []) for name, res in cache["results"].items()}
    curves["SPY (benchmark)"] = cache["benchmark_curve"]

    for name, pairs in curves.items():
        if len(pairs) < MIN_TRADING_DAYS:
            errors.append(f"{name}: only {len(pairs)} days of history")
            continue
        bad = [d for d, v in pairs if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0)]
        if bad:
            errors.append(f"{name}: {len(bad)} missing/invalid values (first at {bad[0]})")
            continue
        last = _day(pairs[-1][0])
        if (end - last).days > MAX_STALENESS_DAYS:
            errors.append(f"{name}: last data point {last} is stale vs end date {end}")
        sharpe, cagr = _curve_stats(pairs)
        if not SHARPE_RANGE[0] <= sharpe <= SHARPE_RANGE[1]:
            errors.append(f"{name}: Sharpe {sharpe:.2f} outside plausible range {SHARPE_RANGE}")
        if not CAGR_RANGE[0] <= cagr <= CAGR_RANGE[1]:
            errors.append(f"{name}: CAGR {cagr:.1%} outside plausible range {CAGR_RANGE}")

    # Every curve, SPY included, must start on the same day at the same value.
    if "risk_free" in cache:
        starts = {name: (pairs[0][0][:10], round(pairs[0][1], 10)) for name, pairs in curves.items() if pairs}
        if len(set(starts.values())) != 1 or next(iter(starts.values()))[1] != 1.0:
            errors.append(f"curves don't share the same $1 starting point: {starts}")
        rf = cache["risk_free"]
        if not rf:
            errors.append("no T-bill history (Sharpe / Sortino would fall back to a fixed rate)")
        elif any(not (math.isfinite(v) and -0.02 <= v <= 0.20) for _, v in rf["monthly"]):
            errors.append("T-bill history contains implausible rates")

    for name, res in cache["results"].items():
        wh = res.get("weight_history") or {}
        if not wh:
            errors.append(f"{name}: no holdings history")
            continue
        latest = wh[max(wh)]
        total = sum(latest.values())
        if not 0.98 <= total <= 1.02 or any(w < -1e-9 for w in latest.values()):
            errors.append(f"{name}: latest weights sum to {total:.3f} or include shorts")

    ff = cache["ff_attribution"]
    if len(ff) != len(EXPECTED_STRATEGIES):
        errors.append(f"Fama-French attribution has {len(ff)} rows, expected {len(EXPECTED_STRATEGIES)}")

    universe = cache.get("universe")
    if universe and universe.get("mode") == "pit":
        log = universe.get("log") or []
        if not log:
            errors.append("point-in-time universe log is empty")
        else:
            coverage = sum(r[2] / r[1] for r in log if r[1]) / len(log)
            full = sum(1 for r in log if r[3] >= universe["top_n"]) / len(log)
            if coverage < MIN_PRICE_COVERAGE:
                errors.append(f"only {coverage:.0%} of S&P 500 members had price data on average")
            if full < MIN_FULL_UNIVERSE_SHARE:
                errors.append(f"only {full:.0%} of rebalances filled the top-{universe['top_n']} universe")

    fund = cache.get("fundamentals") or {}
    if fund.get("source") == "edgar":
        flog = fund.get("log") or []
        if not flog:
            errors.append("EDGAR fundamentals log is empty")
        else:
            v = sum(r[2] / r[1] for r in flog if r[1]) / len(flog)
            q = sum(r[3] / r[1] for r in flog if r[1]) / len(flog)
            if v < MIN_FUNDAMENTALS_COVERAGE or q < MIN_FUNDAMENTALS_COVERAGE:
                errors.append(f"EDGAR coverage too low: Value inputs {v:.0%}, Quality inputs {q:.0%}")

    comparison = cache.get("comparison")
    if universe and universe.get("mode") == "pit":
        comp = (comparison or {}).get("results", {})
        if set(comp) != EXPECTED_STRATEGIES:
            errors.append("hindsight comparison run is missing or incomplete")
        for name, res in comp.items():
            pairs = res.get("equity_curve", [])
            if len(pairs) < MIN_TRADING_DAYS or not all(math.isfinite(v) and v > 0 for _, v in pairs):
                errors.append(f"hindsight comparison: {name} curve is short or invalid")

    xray = cache.get("xray")
    if xray is not None:
        for ticker, fund in xray.get("funds", {}).items():
            reg = fund["regression"]
            a, market = reg["alpha"], reg["betas"]["Mkt-RF"]["value"]
            if not (0.3 <= reg["r_squared"] <= 1.0 and 0.3 <= market <= 1.7):
                errors.append(f"X-ray {ticker}: R-squared {reg['r_squared']:.2f} / market exposure "
                              f"{market:.2f} not plausible for a US stock fund")
            if not a["low"] <= a["value"] <= a["high"]:
                errors.append(f"X-ray {ticker}: alpha is outside its own range")
            if not (abs(a["value"]) < 0.15 and -0.9 < fund["drawdown"]["worst"] < 0):
                errors.append(f"X-ray {ticker}: alpha or worst drop not plausible")
            if len(fund["questions"]) != 5:
                errors.append(f"X-ray {ticker}: expected 5 questions, got {len(fund['questions'])}")

    review = cache.get("drawdown_review")
    if review is not None:
        total = sum(s["contribution"] for s in review["stocks"]) + review["costs"]
        if abs(total - review["drop"]) > 1e-6:
            errors.append(f"drawdown review: contributions add up to {total:.2%}, not the {review['drop']:.2%} drop")
        by_sector = sum(s["contribution"] for s in review["sectors"]) + review["costs"]
        if abs(by_sector - review["drop"]) > 1e-6:
            errors.append(f"drawdown review: sectors add up to {by_sector:.2%}, not {review['drop']:.2%}")

    if previous:
        prev_last = _day(previous["benchmark_curve"][-1][0])
        new_last = _day(cache["benchmark_curve"][-1][0])
        if new_last < prev_last:
            errors.append(f"new data ends {new_last}, earlier than the live data ({prev_last})")

    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache")
    parser.add_argument("--previous")
    args = parser.parse_args()

    with open(args.cache) as f:
        cache = json.load(f)
    previous = None
    if args.previous:
        with open(args.previous) as f:
            previous = json.load(f)

    errors = validate(cache, previous)
    if errors:
        print("Cache validation FAILED — not publishing:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    funds = cache.get("xray", {}).get("funds", {})
    print(f"  [check] Manager X-Ray: {', '.join(funds)}" if funds else
          "  [check] no Manager X-Ray data: that tab will stay hidden")

    review = cache.get("drawdown_review")
    if review:
        unknown = sum(s["start_weight"] for s in review["sectors"] if s["sector"] == "Unclassified")
        print(f"  [check] What Went Wrong: {review['peak']} to {review['low']}, {review['drop']:.1%}; "
              f"{unknown:.0%} of the starting portfolio has no industry code")
    else:
        print("  [check] no drawdown review: that tab will stay hidden")

    # Not an error, but worth a human look: each of these rests on a rule of thumb.
    events = {(e["ticker"], e["date"], e["treatment"], e["return"])
              for log in (cache.get("delistings") or {}).values() for e in log}
    for ticker, day, treatment, ret in sorted(events, key=lambda e: e[1]):
        print(f"  [check] {ticker} stopped trading {day} while held: {treatment} ({ret:+.0%})")

    last = cache["benchmark_curve"][-1][0][:10]
    print(f"Cache OK: {len(cache['results'])} strategies, data through {last}, "
          f"{len(cache['benchmark_curve'])} trading days.")


if __name__ == "__main__":
    main()
