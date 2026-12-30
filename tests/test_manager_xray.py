"""X-ray checks on made-up returns where the right answer is known in advance."""
import numpy as np
import pandas as pd
import pytest

import manager_xray as x


def made_up_factors(months=120, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2010-01", periods=months, freq="M")
    f = pd.DataFrame(rng.normal(0, 0.03, (months, 6)), idx, list(x.FACTOR_NAMES))
    f["RF"] = 0.001
    return f


def test_regression_recovers_the_exposures_it_was_built_from():
    # Built as: T-bill + 0.1% a month + 0.9 x market + 0.4 x value, plus a small wobble.
    # Expected: alpha 12 x 0.1% = 1.2% a year, market 0.9, value 0.4, the rest near 0.
    f = made_up_factors()
    wobble = np.random.default_rng(2).normal(0, 0.0005, len(f))
    r = f["RF"] + 0.001 + 0.9 * f["Mkt-RF"] + 0.4 * f["HML"] + wobble
    reg = x.factor_regression(r, f)
    assert reg["alpha"]["value"] == pytest.approx(0.012, abs=0.002)
    assert reg["alpha"]["low"] < 0.012 < reg["alpha"]["high"]
    assert reg["betas"]["Mkt-RF"]["value"] == pytest.approx(0.9, abs=0.01)
    assert reg["betas"]["HML"]["value"] == pytest.approx(0.4, abs=0.01)
    assert reg["r_squared"] > 0.99
    assert x.significant_tilts(reg["betas"])[0] == "HML"


def test_a_pure_noise_fund_has_no_significant_alpha():
    f = made_up_factors()
    r = f["RF"] + f["Mkt-RF"] + np.random.default_rng(3).normal(0, 0.02, len(f))
    reg = x.factor_regression(r, f)
    assert not x.is_significant(reg["alpha"])


def test_a_change_of_style_is_found():
    # Value exposure is +0.5 for five years, then -0.5 for five.
    f = made_up_factors()
    beta = np.where(np.arange(len(f)) < 60, 0.5, -0.5)
    shift = x.biggest_shift(x.rolling_exposures(f["RF"] + f["Mkt-RF"] + beta * f["HML"], f))
    assert (shift["factor"], shift["from"], shift["to"]) == ("HML", 0.5, -0.5)


def test_return_and_drop_facts_by_hand():
    # Fund: 100 -> 120 -> 90 -> 99. Worst drop 90/120 - 1 = -25%, now 99/120 - 1 = -17.5%.
    # SPY:  100 -> 110 -> 99 -> 110. Over the fund's fall it moved 99/110 - 1 = -10%.
    days = pd.to_datetime(["2020-01-31", "2020-02-28", "2020-03-31", "2020-04-30"])
    fund, spy = pd.Series([100, 120, 90, 99.0], days), pd.Series([100, 110, 99, 110.0], days)
    facts = x.return_facts(fund, spy, "2020-05-01")
    assert facts["drawdown"]["worst"] == pytest.approx(-0.25)
    assert facts["drawdown"]["now"] == pytest.approx(-0.175)
    assert facts["drawdown"]["spy_same_dates"] == pytest.approx(-0.10)
    # Three months took $1 to $0.99, so a year at that pace is 0.99^4 - 1 = -3.94%.
    assert facts["return"] == pytest.approx(0.99 ** 4 - 1)
    assert facts["growth"][0] == ["2020-01", 1.0, 1.0]


def test_an_unfinished_month_is_left_out():
    days = pd.to_datetime(["2020-01-31", "2020-02-28", "2020-03-10"])
    r = x.monthly_returns(pd.Series([100, 110, 50.0], days), "2020-03-11")
    assert [str(p) for p in r.index] == ["2020-02"]


@pytest.mark.parametrize("kind", ["index", "active"])
@pytest.mark.parametrize("alpha", [-0.004, 0.0, 0.004])
def test_always_five_questions_and_no_advice(kind, alpha):
    f = made_up_factors()
    r = f["RF"] + alpha + f["Mkt-RF"] + np.random.default_rng(4).normal(0, 0.005, len(f))
    days = f.index.to_timestamp(how="end").normalize()
    fund = pd.Series((1 + r).cumprod().to_numpy(), days)
    spy = pd.Series((1 + f["Mkt-RF"] + f["RF"]).cumprod().to_numpy(), days)
    facts, reg = x.return_facts(fund, spy, "2020-01-01"), x.factor_regression(r, f)
    shift = x.biggest_shift(x.rolling_exposures(r, f))
    questions, read = x.analyst_questions(kind, facts, reg, shift), x.plain_read("TEST", facts, reg, shift)
    assert len(questions) == 5 and all(q.endswith("?") for q in questions)
    words = " ".join(questions + read).lower().split()
    assert not {"buy", "sell", "recommend"} & set(words)
