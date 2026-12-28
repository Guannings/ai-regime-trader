"""The trading rules and the measures, on windows small enough to work out by hand."""

import numpy as np
import pandas as pd
import pytest

import regime
from conftest import toy

CASH = 0.04 / 365


def test_a_week_worked_out_by_hand():
    #                day:   0     1     2      3      4     5    6
    test = toy(prices=[100, 110, 121, 108.9, 108.9, 120, 90],
               averages=[90, 90, 90, 90, 200, 90, 90])
    probs = np.array([0.60, 0.48, 0.40, 0.55, 0.55, 0.60, 0.99])
    curve, positions = regime.run_rules(test, probs)

    # day 1: yesterday above the average and 0.60 > 0.51: buy (cost), earn +10%
    # day 2: 0.48 is between the thresholds: keep BTC, earn +10%
    # day 3: 0.40 < 0.46: sell (cost), earn a day of cash
    # day 4: 0.55 > 0.51: buy (cost), BTC flat
    # day 5: yesterday below the average: cash whatever the model says (cost)
    # day 6: buy (cost), earn -25%. The 0.99 of the last day is never used.
    assert list(positions) == [1, 1, 0, 1, 0, 1, 0]
    expected = [10000.0]
    expected.append(expected[-1] * 1.10 * 0.999)
    expected.append(expected[-1] * 1.10)
    expected.append(expected[-1] * (1 + CASH) * 0.999)
    expected.append(expected[-1] * 1.00 * 0.999)
    expected.append(expected[-1] * (1 + CASH) * 0.999)
    expected.append(expected[-1] * 0.75 * 0.999)
    assert list(curve.index) == list(test.index)
    assert curve.values == pytest.approx(expected, rel=1e-13)
    assert curve.iloc[1] == pytest.approx(10989.0, rel=1e-13)


def test_todays_position_uses_yesterdays_numbers_not_todays():
    test = toy(prices=[100, 100, 100, 100], averages=[90, 90, 90, 90])
    # a buy signal appears on day 2 only: the position can change on day 3 at the earliest
    _, positions = regime.run_rules(test, np.array([0.40, 0.40, 0.90, 0.40]))
    assert list(positions) == [0, 0, 1, 0]
    # the price falls below its average on day 1 only: cash on day 2, back in on day 3
    test = toy(prices=[100, 80, 100, 100, 100], averages=[90, 90, 90, 90, 90])
    _, positions = regime.run_rules(test, np.array([0.90] * 5))
    assert list(positions) == [1, 0, 1, 1, 0]


def test_the_thresholds_and_the_average_are_strict():
    test = toy(prices=[100] * 6, averages=[90] * 6)
    # exactly 0.51 does not buy; exactly 0.46 does not sell
    _, positions = regime.run_rules(test, np.array([0.51, 0.52, 0.46, 0.45, 0.51, 0.0]))
    assert list(positions) == [0, 1, 1, 0, 0, 0]
    # a price exactly on its average is not above it
    test = toy(prices=[100] * 4, averages=[90, 100, 90, 90])
    _, positions = regime.run_rules(test, np.array([0.90] * 4))
    assert list(positions) == [1, 0, 1, 0]


def test_the_curve_starts_at_10000_and_the_last_position_is_a_placeholder():
    test = toy(prices=[100, 120, 150], averages=[90, 90, 90])
    curve, positions = regime.run_rules(test, np.array([0.90, 0.90, 0.90]))
    assert curve.iloc[0] == 10000.0
    assert len(curve) == len(positions) == 3
    assert list(positions) == [1, 1, 0]
    assert curve.iloc[-1] == pytest.approx(10000 * 1.5 * 0.999)


def test_switches_of_the_rule():
    test = toy(prices=[100, 110, 99, 99, 120], averages=[105, 105, 105, 90, 90])
    probs = np.array([0.90, 0.10, 0.90, 0.48, 0.90])

    # the trend filter alone: in BTC the day after a close above the average
    curve, positions = regime.run_rules(test, probs, use_model=False)
    assert list(positions) == [0, 1, 0, 1, 0]
    assert curve.values == pytest.approx(
        [10000, 10000 * (1 + CASH), 10000 * (1 + CASH) * 0.9 * 0.999,
         10000 * (1 + CASH) ** 2 * 0.9 * 0.999 ** 2,
         10000 * (1 + CASH) ** 2 * 0.9 * 0.999 ** 3 * 120 / 99], rel=1e-13)

    # the model alone: the average is ignored
    _, positions = regime.run_rules(test, probs, use_trend=False)
    assert list(positions) == [1, 0, 1, 1, 0]
    # both
    _, positions = regime.run_rules(test, probs)
    assert list(positions) == [0, 0, 0, 0, 0]
    # other thresholds
    _, positions = regime.run_rules(test, probs, use_trend=False, buy_above=0.95, sell_below=0.05)
    assert list(positions) == [0, 0, 0, 0, 0]
    _, positions = regime.run_rules(test, probs, use_trend=False, buy_above=0.47, sell_below=0.05)
    assert list(positions) == [1, 1, 1, 1, 0]


def test_cost_and_cash_rate_can_be_changed():
    test = toy(prices=[100, 110, 110, 110], averages=[90, 90, 90, 90])
    probs = np.array([0.90, 0.10, 0.10, 0.10])
    free, _ = regime.run_rules(test, probs, cost=0.0)
    assert free.values == pytest.approx([10000, 11000, 11000 * (1 + CASH), 11000 * (1 + CASH) ** 2],
                                        rel=1e-13)
    no_interest, _ = regime.run_rules(test, probs, cash_rate=0.0)
    assert no_interest.values == pytest.approx([10000, 11000 * 0.999, 11000 * 0.999 ** 2,
                                               11000 * 0.999 ** 2], rel=1e-13)
    dear, _ = regime.run_rules(test, probs, cost=0.01, cash_rate=0.365)
    assert dear.values == pytest.approx([10000, 11000 * 0.99, 11000 * 0.99 ** 2 * 1.001,
                                        11000 * 0.99 ** 2 * 1.001 ** 2], rel=1e-13)


def test_the_rules_on_the_made_up_market_against_a_second_implementation(walk, ran):
    """The same rules written a different way: positions first, then money."""
    test, probs, _ = walk
    curve, positions = ran
    price, average = test["BTC"].values, test["SMA_200"].values
    held, expected_positions = 0, []
    for k in range(len(test) - 1):
        if price[k] <= average[k]:
            held = 0
        elif probs[k] > 0.51:
            held = 1
        elif probs[k] < 0.46:
            held = 0
        expected_positions.append(held)
    assert list(positions[:-1]) == expected_positions
    assert positions[-1] == 0

    value, before, expected_curve = 10000.0, 0, [10000.0]
    for k, position in enumerate(expected_positions):
        growth = price[k + 1] / price[k] if position else 1 + CASH
        value *= growth * (0.999 if position != before else 1.0)
        expected_curve.append(value)
        before = position
    assert curve.values == pytest.approx(expected_curve, rel=1e-10)
    # the made-up market exercises every branch
    assert 20 < regime.trades(positions[:-1]) < 200
    assert 0.2 < np.mean(price > average) < 0.8


def test_buy_and_hold():
    test = toy(prices=[50, 100, 25], averages=[1, 1, 1])
    assert list(regime.buy_and_hold(test)) == [10000.0, 20000.0, 5000.0]


def test_measures_by_hand():
    curve = pd.Series([100.0, 110.0, 99.0, 120.0], index=pd.date_range("2022-01-01", periods=4))
    daily = np.array([0.10, -0.10, 120 / 99 - 1])
    result = regime.measures(curve)
    assert result["days"] == 3
    assert result["total_return"] == pytest.approx(0.20)
    assert result["cagr"] == pytest.approx(1.2 ** (365 / 3) - 1)
    assert result["vol"] == pytest.approx(daily.std(ddof=1) * np.sqrt(365))
    assert result["sharpe"] == pytest.approx(daily.mean() / daily.std(ddof=1) * np.sqrt(365))
    assert result["sharpe_over_cash"] == pytest.approx(
        (daily.mean() - 0.04 / 365) / daily.std(ddof=1) * np.sqrt(365))
    assert result["max_drawdown"] == pytest.approx(99 / 110 - 1)
    assert set(result) == {"total_return", "cagr", "vol", "sharpe", "sharpe_over_cash",
                           "max_drawdown", "days"}


def test_measures_of_a_curve_that_never_moves_relative_to_cash():
    flat = pd.Series([100.0] * 5, index=pd.date_range("2022-01-01", periods=5))
    result = regime.measures(flat)
    assert result["sharpe"] == 0.0 and result["sharpe_over_cash"] == 0.0
    assert result["max_drawdown"] == 0.0 and result["total_return"] == 0.0


def test_the_drawdown_is_measured_from_the_highest_point_so_far():
    curve = pd.Series([100.0, 80.0, 200.0, 150.0, 190.0, 120.0],
                      index=pd.date_range("2022-01-01", periods=6))
    assert regime.measures(curve)["max_drawdown"] == pytest.approx(120 / 200 - 1)


def test_trades_counts_every_switch_from_the_position_held_before():
    assert regime.trades(np.array([0, 1, 1, 0, 1])) == 3
    assert regime.trades(np.array([1, 1])) == 1
    assert regime.trades(np.array([1, 1]), before=1) == 0
    assert regime.trades(np.array([0, 0]), before=1) == 1
    assert regime.trades(np.array([], dtype=int)) == 0


def test_a_cost_is_charged_for_every_trade_counted(walk, ran):
    test, probs, _ = walk
    curve, positions = ran
    free, same_positions = regime.run_rules(test, probs, cost=0.0)
    assert np.array_equal(positions, same_positions)
    count = regime.trades(positions[:-1])
    assert curve.iloc[-1] / free.iloc[-1] == pytest.approx(0.999 ** count, rel=1e-10)
