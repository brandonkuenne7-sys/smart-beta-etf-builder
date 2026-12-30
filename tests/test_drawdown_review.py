"""Drawdown review checks on made-up prices, with the arithmetic in the comments."""
import pandas as pd
import pytest

import drawdown_review as dr
from smart_beta_etf_builder import Backtester, Config


def test_contributions_add_up_to_the_drop():
    # 50/50, no costs. A: 100 -> 120 -> 60. B: 100 -> 100 -> 90.
    # Value: 1.00 -> 1.10 (peak) -> 0.30 + 0.45 = 0.75, a drop of 0.75/1.10 - 1 = -31.8%.
    # A lost 0.60 - 0.30 = 0.30 -> 0.30/1.10 = -27.3%. B lost 0.05/1.10 = -4.5%.
    px = pd.DataFrame({"A": [100, 120, 60.0], "B": [100, 100, 90.0]},
                      index=pd.to_datetime(["2019-12-31", "2020-01-02", "2020-01-03"]))
    res = Backtester(Config(start_date="2020-01-01", transaction_cost_bps=0), px).run(
        lambda d: pd.Series({"A": 0.5, "B": 0.5}), "t", track_pnl=True)
    peak, low = dr.find_window(res["equity_curve"])
    assert (str(peak.date()), str(low.date())) == ("2020-01-02", "2020-01-03")
    gains, cost = dr.contributions(res, peak, low)
    assert gains["A"] == pytest.approx(-0.30 / 1.10)
    assert gains["B"] == pytest.approx(-0.05 / 1.10)
    assert gains.sum() + cost == pytest.approx(0.75 / 1.10 - 1)


def test_costs_inside_the_window_are_counted():
    # A month-end rebalance falls between peak and low, so its cost is part of the drop.
    px = pd.DataFrame({"A": [100, 200, 180, 90.0], "B": [100, 100, 100, 100.0]},
                      index=pd.to_datetime(["2019-12-31", "2020-01-30", "2020-01-31", "2020-02-03"]))
    res = Backtester(Config(start_date="2020-01-01", transaction_cost_bps=100), px).run(
        lambda d: pd.Series({"A": 0.5, "B": 0.5}), "t", track_pnl=True)
    peak, low = dr.find_window(res["equity_curve"])
    gains, cost = dr.contributions(res, peak, low)
    curve = res["equity_curve"]
    assert cost < 0
    assert gains.sum() + cost == pytest.approx(curve[low] / curve[peak] - 1)


def test_stock_cap_shares_out_the_excess_in_proportion():
    # A is cut from 50% to 40%. The spare 10% goes to B and C in proportion (30:20):
    # B = 30 + 6 = 36%, C = 20 + 4 = 24%.
    w = dr.limit_weights(pd.Series({"A": .5, "B": .3, "C": .2}), stock_cap=0.4)
    assert w.to_dict() == pytest.approx({"A": .40, "B": .36, "C": .24})


def test_sector_cap_scales_the_sector_down():
    # Technology holds 40 + 20 = 60%, capped at 30%, so both halve: 20% and 10%.
    # The spare 30% goes to C and D, but Energy and Finance have the same 30% limit, so
    # both stop there: 30 + 30 + 30 = 90%. The last 10% has nowhere to go and stays in cash.
    w = dr.limit_weights(pd.Series({"A": .4, "B": .2, "C": .25, "D": .15}), stock_cap=1.0,
                         sectors={"A": "Technology", "B": "Technology", "C": "Energy", "D": "Finance"},
                         sector_cap=0.30)
    assert w.to_dict() == pytest.approx({"A": .20, "B": .10, "C": .30, "D": .30})
    assert w.sum() == pytest.approx(0.90)


def test_unclassified_stocks_are_not_treated_as_one_sector():
    w = dr.limit_weights(pd.Series({"A": .5, "B": .5}), stock_cap=0.5, sectors={}, sector_cap=0.3)
    assert w.to_dict() == pytest.approx({"A": .5, "B": .5})


@pytest.mark.parametrize("sic, name", [
    (3674, "Technology"), (3572, "Technology"), (2834, "Health care"), (1311, "Energy"),
    (6021, "Finance"), (5331, "Retail and wholesale"), (4011, "Other"), (None, "Unclassified")])
def test_industry_from_sic_code(sic, name):
    assert dr.industry(sic) == name
