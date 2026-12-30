"""
Backtest checks on tiny made-up prices. Every expected number is worked out in
the comment above it, so it can be checked with a calculator.

Run:  pip install pytest && python -m pytest tests
"""
import numpy as np
import pandas as pd
import pytest

from smart_beta_etf_builder import (
    Backtester, Config, PerformanceAnalytics, UniverseSelector, average_turnover, buy_and_hold,
)

NAN = float("nan")


def cfg(cost_bps=0.0, start="2020-01-01"):
    return Config(start_date=start, transaction_cost_bps=cost_bps)


def panel(dates, **columns):
    return pd.DataFrame(columns, index=pd.to_datetime(dates), dtype=float)


def fixed(**weights):
    return lambda date: pd.Series(weights)


# ---- weights drift between rebalances ---------------------------------------

def test_weights_drift_between_rebalances():
    # A gains 10% twice, B is flat, 50/50 at the start.
    # Held:             0.50 x 1.10 x 1.10 + 0.50 = 0.605 + 0.50 = 1.1050
    # Old (daily 50/50): 1.05 x 1.05                             = 1.1025
    px = panel(["2019-12-31", "2020-01-02", "2020-01-03"], A=[100, 110, 121], B=[50, 50, 50])
    curve = Backtester(cfg(), px).run(fixed(A=0.5, B=0.5), "t")["equity_curve"]
    assert curve.tolist() == pytest.approx([1.0, 1.05, 1.105])


def test_turnover_is_charged_from_drifted_weights():
    # A doubles in January, B is flat. $0.50 + $0.50 becomes $1.00 + $0.50 = $1.50,
    # so A has drifted to 2/3 and B to 1/3. Getting back to 50/50 means selling
    # 2/3 - 1/2 = 1/6 of the portfolio. The old code compared 50/50 with 50/50 and
    # charged nothing.
    # Cost at 100 bps: opening trade 1.00 x 1% = 1%, January 1/6 x 1%.
    # February: A and B both flat, so the end value is 0.99 x 1.5 x (1 - 0.01/6).
    px = panel(["2019-12-31", "2020-01-31", "2020-02-28"], A=[10, 20, 20], B=[10, 10, 10])
    res = Backtester(cfg(cost_bps=100), px).run(fixed(A=0.5, B=0.5), "t")
    turnover = res["turnover_history"]
    assert turnover.iloc[0] == pytest.approx(1.0)
    assert turnover.iloc[1] == pytest.approx(1 / 6)
    assert res["equity_curve"].iloc[-1] == pytest.approx(0.99 * 1.5 * (1 - 0.01 / 6))
    # The average leaves out the opening purchase: (1/6 + 0) / 2
    assert average_turnover(turnover) == pytest.approx(1 / 12)


def test_weights_below_one_leave_cash():
    # 60% in A, which gains 10%: 0.60 x 1.10 + 0.40 cash = 1.06
    px = panel(["2019-12-31", "2020-01-02"], A=[100, 110])
    res = Backtester(cfg(), px).run(fixed(A=0.6), "t")
    assert res["equity_curve"].iloc[-1] == pytest.approx(1.06)


# ---- missing prices ------------------------------------------------------------

def test_gap_that_ends_books_the_whole_move():
    # A: 100, no price for two days, then 80. The 20% loss is real.
    # 0.5 x 0.80 + 0.5 = 0.90. The old code read the gap as 0% and lost the drop.
    px = panel(["2019-12-31", "2020-01-02", "2020-01-03", "2020-01-06"],
               A=[100, NAN, NAN, 80], B=[50, 50, 50, 50])
    curve = Backtester(cfg(), px).run(fixed(A=0.5, B=0.5), "t")["equity_curve"]
    assert curve.tolist() == pytest.approx([1.0, 1.0, 1.0, 0.90])


def delisting_panel(a_prices):
    days = pd.bdate_range("2019-12-31", periods=15)
    return panel(days, A=a_prices + [NAN] * (15 - len(a_prices)), B=[50] * 15)


def test_takeover_is_cashed_out_at_the_last_price():
    # A trades at 100, 120 (a bid), then stops. 0.5 x 1.20 + 0.5 = 1.10, then flat cash.
    res = Backtester(cfg(), delisting_panel([100, 120])).run(fixed(A=0.5, B=0.5), "t")
    assert res["equity_curve"].iloc[-1] == pytest.approx(1.10)
    [event] = res["delistings"]
    assert (event["ticker"], event["treatment"], event["return"]) == ("A", "cashed out as a takeover", 0.0)
    assert event["weight"] == pytest.approx(0.60 / 1.10)


def test_failure_takes_a_further_write_down():
    # A falls from 100 to 40 (-60%, past the 50% line), then stops trading.
    # 0.5 x 0.40 = 0.20, written down 30% -> 0.14, plus 0.50 in B = 0.64.
    # The old code would have stopped at 0.70.
    res = Backtester(cfg(), delisting_panel([100, 40])).run(fixed(A=0.5, B=0.5), "t")
    assert res["equity_curve"].iloc[2] == pytest.approx(0.64)
    assert res["equity_curve"].iloc[-1] == pytest.approx(0.64)
    assert res["delistings"][0]["return"] == -0.30


def test_prices_a_few_days_late_are_not_a_delisting():
    # A's last price is 3 days before the data ends: a data lag, so it is held.
    res = Backtester(cfg(), delisting_panel([100] * 12)).run(fixed(A=0.5, B=0.5), "t")
    assert res["delistings"] == []


def test_stock_without_a_quote_today_cannot_be_selected():
    # Yesterday's price is carried forward for the factor maths, but A didn't trade
    # on the decision date, so only B is eligible.
    px = panel(["2020-01-30", "2020-01-31"], A=[100, NAN], B=[50, 50])
    c = Config(universe_mode="fixed", min_history_coverage=0.0)
    selector = UniverseSelector(c, px.ffill(), quoted=px.notna())
    assert selector.eligible(pd.Timestamp("2020-01-31")) == ["B"]


# ---- SPY and the strategies start together --------------------------------------

def test_spy_and_strategies_share_the_first_day():
    # Same prices, no costs: a strategy holding only "SPY" must equal buy-and-hold
    # exactly, including the first day's -2%. The old code set SPY's first day to 0%.
    px = panel(["2019-12-31", "2020-01-02", "2020-01-03"], SPY=[100, 98, 99])
    bt = Backtester(cfg(), px)
    strategy = bt.run(fixed(SPY=1.0), "t")["equity_curve"]
    spy = buy_and_hold(px["SPY"], bt.curve_index)
    assert spy.tolist() == pytest.approx([1.0, 0.98, 0.99])
    pd.testing.assert_series_equal(strategy, spy, check_names=False)


# ---- the daily gains add up -------------------------------------------------------

def test_stock_gains_minus_costs_equal_the_change_in_value():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2019-12-31", "2020-06-30")
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(days), 4)), axis=0)),
                      index=days, columns=list("ABCD"))
    px.iloc[50:, 3] = NAN   # one of them stops trading
    c = cfg(cost_bps=10)
    res = Backtester(c, px).run(lambda d: px.loc[d].dropna(), "t", track_pnl=True)
    gains = sum(day.sum() for day in res["pnl"].values())
    assert gains - res["costs"].sum() == pytest.approx(res["equity_curve"].iloc[-1] - 1)


# ---- Sharpe, Sortino and the risk-free rate -----------------------------------------

def curve_from(returns, start="2019-12-31"):
    days = pd.bdate_range(start, periods=len(returns) + 1)
    return pd.Series(np.cumprod([1.0] + [1 + r for r in returns]), index=days)


def test_sharpe_and_sortino_by_hand():
    # Daily returns +2%, -1%, +2%, -1% with a zero risk-free rate. Mean = 0.5%.
    # Sample std:  every day is 1.5% from the mean -> sqrt(4 x 1.5^2 / 3) = 1.7321%
    # Sharpe:      0.5 / 1.7321 x sqrt(252)                               = 4.583
    # Downside:    sqrt((0 + 1 + 0 + 1) / 4) = 0.7071%
    # Sortino:     0.5 / 0.7071 x sqrt(252)                               = 11.225
    # (The old Sortino used the spread AMONG losing days. Both losses are -1%, so
    # the spread is zero and it could not give an answer at all.)
    c = Config(risk_free_annual=0.0)
    m = PerformanceAnalytics(c).compute_metrics(curve_from([0.02, -0.01, 0.02, -0.01]))
    assert m["Sharpe"] == pytest.approx(4.583, abs=1e-3)
    assert m["Sortino"] == pytest.approx(11.225, abs=1e-3)


def test_t_bill_rate_uses_the_previous_month_end():
    # 0% at end-December, 5.04% at end-January: January days pay 0, February days
    # pay 5.04% / 252 = 0.02% a day.
    rf = pd.Series([0.0, 0.0504], index=pd.to_datetime(["2019-12-31", "2020-01-31"]))
    daily = PerformanceAnalytics(Config(), rf).daily_risk_free(
        pd.to_datetime(["2020-01-02", "2020-01-31", "2020-02-03"]))
    assert daily.tolist() == pytest.approx([0.0, 0.0, 0.0002])


def test_cash_like_returns_have_zero_sharpe():
    # Beating T-bills by nothing on average must score 0: +1% and -1% around the
    # 0.02% daily T-bill return.
    rf = pd.Series([0.0504], index=pd.to_datetime(["2019-11-29"]))
    m = PerformanceAnalytics(Config(), rf).compute_metrics(curve_from([0.0102, -0.0098]))
    assert m["Sharpe"] == pytest.approx(0.0, abs=1e-9)
    assert m["Sortino"] == pytest.approx(0.0, abs=1e-9)
