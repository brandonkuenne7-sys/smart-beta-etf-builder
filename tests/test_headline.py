"""The one-sentence takeaway must follow the numbers, whichever way they point."""
import pandas as pd

from smart_beta_etf_builder import build_takeaway, significant_alphas


def report(**rows):
    return pd.DataFrame(rows, index=["CAGR", "Max Drawdown", "Drop From Peak"]).T.rename(
        index={"SPY": "SPY (Benchmark)"})


def alphas(**t_stats):
    return pd.DataFrame({"Alpha t-stat": t_stats})


def test_winner_with_a_big_current_drop_and_no_significance():
    text = build_takeaway(report(Momentum=[.175, -.48, -.40], Value=[.11, -.40, -.13], SPY=[.131, -.34, -.06]),
                          alphas(Momentum=1.7, Value=-0.5), "2015-01-01")
    assert text == ("Momentum returned the most since 2015 (17.5% a year vs. 13.1% for SPY), but it is now 40% "
                    "below its peak, and none of the 2 strategies shows an edge that can be told apart from luck.")


def test_nothing_beat_spy():
    text = build_takeaway(report(Value=[.11, -.40, -.02], SPY=[.131, -.34, -.06]), alphas(Value=0.1), "2015-01-01")
    assert text.startswith("No strategy beat SPY since 2015: the closest, Value, returned 11.0% a year vs. 13.1%, "
                           "and it fell as much as 40% along the way")


def test_significant_alpha_is_named_but_a_negative_one_is_not():
    ff = alphas(Momentum=2.5, Value=-3.0)
    assert significant_alphas(ff) == ["Momentum"]
    text = build_takeaway(report(Momentum=[.175, -.48, -.40], Value=[.11, -.40, -.13], SPY=[.131, -.34, -.06]),
                          ff, "2015-01-01")
    assert "only 1 of 2 strategies (Momentum) shows a statistically significant edge" in text


def test_missing_attribution_is_admitted():
    text = build_takeaway(report(Value=[.14, -.40, -.02], SPY=[.131, -.34, -.06]), pd.DataFrame(), "2015-01-01")
    assert text.endswith("whether any strategy has a real edge was not tested in this snapshot.")
