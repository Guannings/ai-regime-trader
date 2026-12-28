"""The evaluation: the windows, forecast skill, shifted forecasts, trades, reruns, tables and charts."""

import hashlib
import json
import platform

import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.metrics import roc_auc_score

import evaluate
import regime
from conftest import FREEZE, made_up_prices, toy


# ------------------------------------------------------------- the windows
def test_freeze_position():
    index = pd.DatetimeIndex(["2022-01-01", "2022-01-02", "2022-01-04", "2022-01-05"])
    assert evaluate.freeze_position(index, "2022-01-02") == 1
    assert evaluate.freeze_position(index, "2022-01-03") == 1      # a missing day: the day before
    assert evaluate.freeze_position(index, "2022-01-04") == 2
    assert evaluate.freeze_position(index, "2021-12-31") == -1
    assert evaluate.freeze_position(index, "2023-01-01") == 3


def test_two_windows_by_hand():
    index = pd.date_range("2022-01-01", periods=8)
    curve = pd.Series([100.0, 110, 121, 115, 130, 125, 140, 133], index=index)
    #                  held from day k to day k + 1; the last entry is the placeholder
    positions = np.array([1, 1, 0, 1, 1, 0, 1, 0])
    result = evaluate.two_windows(curve, positions, "2022-01-05")           # day 4

    tuned = result["tuned"]
    assert tuned["days"] == 4
    assert tuned["total_return"] == pytest.approx(0.30)
    assert tuned["max_drawdown"] == pytest.approx(115 / 121 - 1)
    assert tuned["days_in_btc"] == pytest.approx(3 / 4)                     # positions 0..3
    assert tuned["trades"] == 3                                             # buy, sell, buy
    for key, value in regime.measures(curve.iloc[:5]).items():
        assert tuned[key] == pytest.approx(value)

    since = result["since_freeze"]
    assert since["days"] == 3
    assert since["total_return"] == pytest.approx(133 / 130 - 1)
    assert since["days_in_btc"] == pytest.approx(2 / 3)                     # positions 4..6
    assert since["trades"] == 2                                             # held on entry; sell, buy
    for key, value in regime.measures(curve.iloc[4:]).items():
        assert since[key] == pytest.approx(value)


def test_two_windows_needs_the_freeze_inside_the_window():
    index = pd.date_range("2022-01-01", periods=8)
    curve = pd.Series(np.linspace(100, 107, 8), index=index)
    positions = np.zeros(8, dtype=int)
    for bad in ("2021-06-01", "2022-01-02", "2022-01-07", "2022-06-01"):
        with pytest.raises(ValueError):
            evaluate.two_windows(curve, positions, bad)
    evaluate.two_windows(curve, positions, "2022-01-03")
    evaluate.two_windows(curve, positions, "2022-01-06")


def test_the_two_windows_add_up_to_the_whole(ran):
    curve, positions = ran
    result = evaluate.two_windows(curve, positions, FREEZE)
    whole = curve.iloc[-1] / curve.iloc[0]
    assert (1 + result["tuned"]["total_return"]) * (1 + result["since_freeze"]["total_return"]) \
        == pytest.approx(whole, rel=1e-12)
    assert result["tuned"]["days"] + result["since_freeze"]["days"] == len(curve) - 1
    assert result["tuned"]["trades"] + result["since_freeze"]["trades"] == regime.trades(positions[:-1])
    f = evaluate.freeze_position(curve.index, FREEZE)
    assert curve.index[f] == pd.Timestamp(FREEZE)
    # in this market BTC is held across the freeze date, which the trade count must handle
    assert positions[f - 1] == 1 and positions[f] == 1
    assert result["since_freeze"]["trades"] == regime.trades(positions[f:-1], before=1)
    assert result["since_freeze"]["trades"] == regime.trades(positions[f:-1]) - 1


def test_whole_window_by_hand():
    index = pd.date_range("2022-01-01", periods=6)
    curve = pd.Series([100.0, 110, 121, 115, 130, 125], index=index)
    positions = np.array([1, 1, 0, 1, 0, 0])                # the last entry is the placeholder
    result = evaluate.whole_window(curve, positions)
    assert result["days"] == 5 and result["total_return"] == pytest.approx(0.25)
    assert result["days_in_btc"] == pytest.approx(3 / 5)    # the placeholder is not a day held
    assert result["trades"] == 4                            # buy, sell, buy, sell
    for key, value in regime.measures(curve).items():
        assert result[key] == pytest.approx(value)
    assert evaluate.whole(curve, positions) == {
        key: result[key] for key in ("total_return", "sharpe", "max_drawdown", "trades", "days_in_btc")}


def test_earlier_days_stop_the_day_before_the_tuned_backtest(data):
    earlier = evaluate.earlier_days(data)
    assert earlier.index[-1] == pd.Timestamp("2020-12-31")
    assert earlier.index[0] == data.index[0]
    assert evaluate.EARLIER_START == "2018-01-01"


def test_the_published_refit_calendar_carried_back(data):
    # 2018, 2019 and 2020 hold 1,096 days; sixty-day steps back from 1 January 2021 land on day 16
    assert evaluate.carried_back_phase(1096) == 16
    assert evaluate.carried_back_phase(1095) == 15
    assert evaluate.carried_back_phase(120) == 0
    assert evaluate.carried_back_phase(100, interval=30) == 10
    early = evaluate.earlier_days(data)
    test, _, refits = regime.walk_forward(early, test_start="2018-01-01", phase=16)
    days = [day for day, _ in refits]
    assert days[:3] == [pd.Timestamp("2018-01-01"), pd.Timestamp("2018-01-17"),
                        pd.Timestamp("2018-03-18")]
    # the next step after the last one is the first day of the published backtest
    assert days[-1] + pd.Timedelta(days=60) == pd.Timestamp("2021-01-01")
    assert all((b - a).days == 60 for a, b in zip(days[1:], days[2:]))


def test_simple_rules_are_the_rules_with_one_part_removed(walk):
    test, probs, _ = walk
    runs = evaluate.simple_rules(test, probs)
    assert list(runs) == ["rules", "buy_and_hold", "trend_only", "model_only", "cash",
                          "rules_if_cash_earned_nothing", "trend_only_if_cash_earned_nothing"]
    expected = {
        "rules": regime.run_rules(test, probs),
        "trend_only": regime.run_rules(test, probs, use_model=False),
        "model_only": regime.run_rules(test, probs, use_trend=False),
        "rules_if_cash_earned_nothing": regime.run_rules(test, probs, cash_rate=0.0),
        "trend_only_if_cash_earned_nothing": regime.run_rules(test, probs, use_model=False,
                                                             cash_rate=0.0),
    }
    for name, (curve, positions) in expected.items():
        assert runs[name][0].equals(curve) and np.array_equal(runs[name][1], positions), name
    assert runs["buy_and_hold"][0].equals(regime.buy_and_hold(test))
    assert (runs["cash"][1] == 0).all()
    assert runs["cash"][0].iloc[-1] == pytest.approx(10000 * (1 + 0.04 / 365) ** (len(test) - 1))
    # paying nothing on cash changes the money, not the positions
    assert np.array_equal(runs["rules_if_cash_earned_nothing"][1], runs["rules"][1])
    assert runs["rules_if_cash_earned_nothing"][0].iloc[-1] < runs["rules"][0].iloc[-1]
    assert runs["trend_only_if_cash_earned_nothing"][0].iloc[-1] < runs["trend_only"][0].iloc[-1]


# ----------------------------------------------------------- small summaries
def test_spread_versus_and_describe():
    assert evaluate.spread([4, 1, 9, 2]) == {"min": 1.0, "median": 3.0, "max": 9.0}
    assert evaluate.spread([np.nan, 2.0, 4.0]) == {"min": 2.0, "median": 3.0, "max": 4.0}
    assert evaluate.spread([np.nan, np.nan]) is None and evaluate.spread([]) is None

    values = [0.05, 0.05 + 1e-15, -0.02, 0.09, 0.05 - 1e-15, 0.30]
    assert evaluate.versus(values, 0.05) == {"above": 2, "level": 3, "below": 1}
    assert evaluate.versus(values, 0.05 + 1e-9) == {"above": 2, "level": 0, "below": 4}
    assert evaluate.versus([-0.2, -0.5, -0.7], -0.5) == {"above": 1, "level": 1, "below": 1}
    assert evaluate.versus([1.0, 2.0], 5.0) == {"above": 0, "level": 0, "below": 2}

    result = evaluate.describe([4, 1, 9, 2], published=4, trend_only=3)
    assert result == {"min": 1.0, "median": 3.0, "max": 9.0,
                      "benchmarks": {"published": 4.0, "trend_only": 3.0},
                      "versus_published": {"above": 1, "level": 1, "below": 2},
                      "versus_trend_only": {"above": 2, "level": 0, "below": 2}}
    assert evaluate.describe([4, 1]) == {"min": 1.0, "median": 2.5, "max": 4.0}
    assert evaluate.describe([np.nan], published=1.0) is None


def test_rank_link_treats_runs_that_ended_level_as_ties():
    first = [1.0, 2.0, 3.0, 4.0, 5.0]
    # three runs that ended level but for the last bit of a float, one far above, one below
    second = [0.5, 0.5 + 1e-13, 0.5 - 1e-13, 50.0, 0.1]
    # ranks 3, 3, 3, 5, 1 against 1, 2, 3, 4, 5. Only the order counts, not the size of
    # the 50: a plain correlation of these numbers would be positive.
    assert evaluate.rank_link(first, second) == pytest.approx(-2 / np.sqrt(80))
    assert np.corrcoef(first, second)[0, 1] > 0.3
    assert evaluate.rank_link(first, first) == pytest.approx(1.0)
    assert evaluate.rank_link(first, [-x for x in first]) == pytest.approx(-1.0)
    assert evaluate.rank_link(pd.Series(first, index=list("abcde")), np.array(second)) \
        == pytest.approx(-2 / np.sqrt(80))


# ------------------------------------------------------------- forecast skill
def skill_frame():
    test = toy(prices=[100] * 10, averages=[90] * 10)
    test["Target"] = [1, 0, 1, 1, 0, 0, 1, 0, np.nan, np.nan]
    probs = np.array([0.9, 0.2, 0.6, 0.7, 0.4, 0.55, 0.45, 0.1, 0.99, 0.01])
    return test, probs


def test_forecast_skill_by_hand():
    test, probs = skill_frame()
    result = evaluate.forecast_skill(test, probs, 0, 10)
    assert set(result) == {"days", "up_share", "said_up_share", "accuracy", "balanced_accuracy", "auc"}
    assert result["days"] == 8                                # two days have no outcome
    assert result["up_share"] == 0.5
    assert result["said_up_share"] == pytest.approx(4 / 8)    # 0.9, 0.6, 0.7, 0.55
    assert result["accuracy"] == pytest.approx(6 / 8)         # wrong on 0.55 (fell) and 0.45 (rose)
    # three of the four up days were called up, three of the four down days were called down
    assert result["balanced_accuracy"] == pytest.approx(0.75)
    # 16 pairs of an up day and a down day; the up day has the higher probability in 15
    assert result["auc"] == pytest.approx(15 / 16)

    part = evaluate.forecast_skill(test, probs, 2, 6)         # days 2, 3, 4, 5
    assert part["days"] == 4
    assert part["up_share"] == 0.5
    assert part["accuracy"] == pytest.approx(3 / 4)
    assert part["balanced_accuracy"] == pytest.approx(3 / 4)  # both up days right, one of two down days
    assert part["auc"] == 1.0


def test_balanced_accuracy_does_not_reward_always_giving_the_commoner_answer():
    test, probs = skill_frame()
    always_up = np.full(10, 0.9)
    result = evaluate.forecast_skill(test, always_up, 3, 8)   # outcomes 1, 0, 0, 1, 0
    assert result["up_share"] == pytest.approx(0.4)
    assert result["accuracy"] == pytest.approx(0.4) and result["balanced_accuracy"] == 0.5
    always_down = np.full(10, 0.1)
    result = evaluate.forecast_skill(test, always_down, 3, 8)
    assert result["accuracy"] == pytest.approx(0.6) and result["balanced_accuracy"] == 0.5
    # uneven days: 0.9, 0.2, 0.6 for outcomes 1, 0, 1 and then 0.7 for an up day
    result = evaluate.forecast_skill(test, probs, 0, 4)       # outcomes 1, 0, 1, 1: all four right
    assert result["accuracy"] == 1.0 and result["balanced_accuracy"] == 1.0
    wrong_on_the_one_down_day = np.array([0.9, 0.8, 0.6, 0.7] + [0.5] * 6)
    result = evaluate.forecast_skill(test, wrong_on_the_one_down_day, 0, 4)
    assert result["accuracy"] == pytest.approx(3 / 4) and result["balanced_accuracy"] == 0.5


def test_the_ranking_score_is_left_out_when_every_day_went_the_same_way():
    test, probs = skill_frame()
    result = evaluate.forecast_skill(test, probs, 4, 6)       # outcomes 0, 0
    assert result["auc"] is None and result["balanced_accuracy"] is None
    assert result["days"] == 2 and result["up_share"] == 0.0 and result["accuracy"] == 0.5
    assert evaluate.shifted_auc(test, probs, 4, 6) is None
    assert evaluate.shifted_auc(test, probs, 0, 10) is None   # eight days: no shift of 30 fits
    assert evaluate.auc(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9])) is None
    assert evaluate.auc(np.array([0, 1, 1]), np.array([0.2, 0.5, 0.9])) == 1.0
    assert evaluate.auc(np.array([1, 0, 1]), np.array([0.2, 0.5, 0.9])) == 0.5


def test_a_probability_of_exactly_one_half_is_not_read_as_up():
    test, probs = skill_frame()
    probs = probs.copy()
    probs[0] = 0.5                                            # day 0 rose
    result = evaluate.forecast_skill(test, probs, 0, 10)
    assert result["said_up_share"] == pytest.approx(3 / 8)
    assert result["accuracy"] == pytest.approx(5 / 8)
    assert result["balanced_accuracy"] == pytest.approx((2 / 4 + 3 / 4) / 2)


def test_shifted_auc_by_hand():
    rng = np.random.default_rng(1)
    test = toy(prices=[100] * 80, averages=[90] * 80)
    test["Target"] = rng.integers(0, 2, 80).astype(float)
    test.iloc[-5:, test.columns.get_loc("Target")] = np.nan
    probs = rng.uniform(0.3, 0.7, 80)
    result = evaluate.shifted_auc(test, probs, 5, 80, smallest=30)

    outcome = test["Target"].values[5:75].astype(int)
    said = probs[5:75]
    scores = np.array([roc_auc_score(outcome, np.roll(said, k)) for k in range(30, 41)])
    assert result["shifts"] == 11                             # 30 .. 40 of 70 days
    assert result["median"] == pytest.approx(np.median(scores))
    assert result["low"] == pytest.approx(np.percentile(scores, 2.5))
    assert result["high"] == pytest.approx(np.percentile(scores, 97.5))
    assert result["at_least_as_good"] == int((scores >= roc_auc_score(outcome, said)).sum())
    assert 0 < result["at_least_as_good"] < 11


def test_a_shift_that_scores_the_same_counts_as_at_least_as_good():
    test = toy(prices=[100] * 70, averages=[90] * 70)
    rng = np.random.default_rng(3)
    test["Target"] = np.tile(rng.integers(0, 2, 35), 2).astype(float)
    probs = np.tile(rng.uniform(0.3, 0.7, 35), 2)          # the same 35 days twice over
    result = evaluate.shifted_auc(test, probs, 0, 70, smallest=30)
    assert result["shifts"] == 11                          # 30 .. 40; the shift of 35 changes nothing
    scores = [roc_auc_score(test["Target"].astype(int), np.roll(probs, k)) for k in range(30, 41)]
    real = roc_auc_score(test["Target"].astype(int), probs)
    assert scores[5] == real
    assert result["at_least_as_good"] == sum(score >= real for score in scores)
    # a count of the strictly better shifts would leave the equal ones out
    assert result["at_least_as_good"] > sum(score > real for score in scores)


def test_shifting_a_perfect_forecast_makes_it_worse():
    test = toy(prices=[100] * 100, averages=[90] * 100)
    rng = np.random.default_rng(2)
    test["Target"] = rng.integers(0, 2, 100).astype(float)
    perfect = np.where(test["Target"] == 1, 0.8, 0.2)
    result = evaluate.shifted_auc(test, perfect, 0, 100)
    assert result["at_least_as_good"] == 0
    assert result["high"] < 0.8


def test_shifted_forecasts_are_the_rules_on_moved_forecasts(walk):
    test, probs, _ = walk
    shifts = evaluate.shifted_forecasts(test, probs, evaluate.tuned_and_since(FREEZE))
    assert list(shifts["shift"]) == list(range(30, len(probs) - 30 + 1))
    assert list(shifts.columns) == ["shift", "total_return", "sharpe", "max_drawdown", "trades",
                                    "days_in_btc", "since_freeze"]
    for k in (30, 400, len(probs) - 30):
        moved = np.concatenate([probs[-k:], probs[:-k]])      # day d gets the forecast of day d - k
        curve, positions = regime.run_rules(test, moved)
        expected = evaluate.two_windows(curve, positions, FREEZE)
        row = shifts[shifts["shift"] == k].iloc[0]
        assert row["total_return"] == pytest.approx(expected["tuned"]["total_return"], abs=1e-14)
        assert row["sharpe"] == pytest.approx(expected["tuned"]["sharpe"], abs=1e-14)
        assert row["max_drawdown"] == pytest.approx(expected["tuned"]["max_drawdown"], abs=1e-14)
        assert row["trades"] == expected["tuned"]["trades"]
        assert row["days_in_btc"] == pytest.approx(expected["tuned"]["days_in_btc"], abs=1e-14)
        assert row["since_freeze"] == pytest.approx(expected["since_freeze"]["total_return"], abs=1e-14)
    assert shifts["total_return"].nunique() > 500

    whole = evaluate.shifted_forecasts(test, probs, evaluate.whole, smallest=500)
    assert list(whole["shift"]) == list(range(500, len(probs) - 500 + 1))
    curve, positions = regime.run_rules(test, np.roll(probs, 500))
    assert whole.iloc[0]["total_return"] == pytest.approx(curve.iloc[-1] / curve.iloc[0] - 1)
    assert whole.iloc[0]["max_drawdown"] == pytest.approx(regime.measures(curve)["max_drawdown"])


def test_shift_summary_by_hand():
    shifts = pd.DataFrame({
        "shift": [30, 31, 32, 33],
        "total_return": [0.50, 1.00, 2.00, 0.10],
        "sharpe": [0.40, 0.90, 1.10, 0.20],
        "max_drawdown": [-0.30, -0.20, -0.50, -0.70],
        "days_in_btc": [0.30, 0.32, 0.34, 0.36],
        "since_freeze": [0.05, 0.02, -0.02, 0.09]})
    published = {"total_return": 1.00, "sharpe": 1.00, "max_drawdown": -0.30}
    trend = {"total_return": 0.50, "sharpe": 0.30, "max_drawdown": -0.50}
    result = evaluate.shift_summary(shifts, published, trend,
                                    since={"published": 0.03, "trend_only": 0.05})
    assert result["shifts"] == 4
    assert result["total_return"] == {
        "min": 0.10, "median": 0.75, "max": 2.00,
        "benchmarks": {"published": 1.00, "trend_only": 0.50},
        "versus_published": {"above": 1, "level": 1, "below": 2},
        "versus_trend_only": {"above": 2, "level": 1, "below": 1}}
    assert result["sharpe"]["benchmarks"] == {"published": 1.00, "trend_only": 0.30}
    assert result["max_drawdown"]["benchmarks"] == {"published": -0.30, "trend_only": -0.50}
    assert result["since_freeze"]["benchmarks"] == {"published": 0.03, "trend_only": 0.05}
    assert result["sharpe"]["versus_published"] == {"above": 1, "level": 0, "below": 3}
    assert result["sharpe"]["versus_trend_only"] == {"above": 3, "level": 0, "below": 1}
    # a drawdown of -0.20 is above (smaller than) one of -0.30
    assert result["max_drawdown"]["versus_published"] == {"above": 1, "level": 1, "below": 2}
    assert result["max_drawdown"]["versus_trend_only"] == {"above": 2, "level": 1, "below": 1}
    assert result["days_in_btc"] == pytest.approx({"min": 0.30, "median": 0.33, "max": 0.36})
    assert result["since_freeze"]["versus_published"] == {"above": 2, "level": 0, "below": 2}
    assert result["since_freeze"]["versus_trend_only"] == {"above": 1, "level": 1, "below": 2}

    plain = evaluate.shift_summary(shifts, published, trend)
    assert "since_freeze" not in plain
    assert plain["total_return"] == result["total_return"]


def test_a_run_against_copies_of_its_own_forecasts(walk):
    test, probs, _ = walk
    result = evaluate.own_copies(test, probs)
    mine = evaluate.whole(*regime.run_rules(test, probs))
    copies = evaluate.shifted_forecasts(test, probs, evaluate.whole)
    assert set(result) == {"total_return", "sharpe", "max_drawdown", "days_in_btc"}
    for key in ("total_return", "sharpe", "max_drawdown"):
        assert result[key] == pytest.approx((copies[key] >= mine[key]).mean())
        assert 0 <= result[key] <= 1
    assert result["days_in_btc"] == pytest.approx(copies["days_in_btc"].median())
    # a forecast that says nothing new each day is exactly as good as all of its copies
    flat = evaluate.own_copies(test, np.full(len(probs), 0.6))
    assert flat["total_return"] == flat["sharpe"] == flat["max_drawdown"] == 1.0
    # and one that knew every rise in advance beats nearly all of them
    rises = (test["BTC"].shift(-1) > test["BTC"]).values
    perfect = evaluate.own_copies(test, np.where(rises, 0.9, 0.1))
    assert perfect["total_return"] < 0.01 and perfect["sharpe"] < 0.01


# --------------------------------------------------------------------- trades
def test_round_trips_by_hand():
    index = pd.date_range("2022-01-01", periods=9)
    curve = pd.Series([100.0, 110, 121, 115, 115, 130, 125, 140, 154], index=index)
    positions = np.array([1, 1, 0, 0, 1, 0, 1, 1, 0])        # the last entry is the placeholder
    trips = evaluate.round_trips(curve, positions)
    assert list(trips.columns) == ["entry", "exit", "days", "return"]
    assert list(trips["entry"]) == [index[0], index[4], index[6]]
    assert list(trips["exit"]) == [index[2], index[5], index[8]]   # the last one is still open
    assert list(trips["days"]) == [2, 1, 2]
    assert list(trips["return"]) == pytest.approx([0.21, 130 / 115 - 1, 154 / 125 - 1])


def test_round_trips_with_no_trade_and_with_one_long_trade():
    index = pd.date_range("2022-01-01", periods=4)
    curve = pd.Series([100.0, 101, 102, 103], index=index)
    assert len(evaluate.round_trips(curve, np.array([0, 0, 0, 0]))) == 0
    trips = evaluate.round_trips(curve, np.array([1, 1, 1, 0]))
    assert len(trips) == 1
    assert trips["days"].iloc[0] == 3 and trips["return"].iloc[0] == pytest.approx(0.03)


def test_trade_summary_by_hand():
    index = pd.date_range("2022-01-01", periods=12)
    curve = pd.Series([100.0, 120, 120, 132, 132, 125.4, 125.4, 150.48, 150.48, 150.48, 160, 170],
                      index=index)
    # four stays that end before day 8, a flat one that ends exactly on it, one that starts
    # before it and ends after it, and one that lies wholly after it
    trips = pd.DataFrame({"entry": index[[0, 2, 4, 6, 7, 7, 9]],
                          "exit": index[[1, 3, 5, 7, 8, 10, 11]],
                          "days": [1, 1, 1, 1, 1, 3, 2],
                          "return": [0.20, 0.10, -0.05, 0.20, 0.0, 0.5, 0.9]})
    result = evaluate.trade_summary(trips, curve, "2022-01-09")             # the freeze date is day 8
    assert result["count"] == 5                     # only the stays that had ended by then
    assert result["winners"] == 3                   # a flat stay is not a winner
    assert result["median_days"] == 1.0
    assert result["best"]["return"] == pytest.approx(0.20)
    assert result["best"]["entry"] in ("2022-01-01", "2022-01-07")
    assert result["best_three_returns"] == pytest.approx([0.20, 0.20, 0.10])
    whole = np.log(150.48 / 100)
    assert result["best_share_of_growth"] == pytest.approx(np.log(1.2) / whole)
    assert result["best_three_share_of_growth"] == pytest.approx(np.log(1.2 * 1.2 * 1.1) / whole)
    assert result["all_but_best_three_return"] == pytest.approx(-0.05)
    assert evaluate.trade_summary(trips, curve, "2022-01-08")["count"] == 4      # a day earlier


def test_round_trips_of_the_made_up_market_rebuild_the_curve(walk, ran):
    test, probs, _ = walk
    curve, positions = ran
    trips = evaluate.round_trips(curve, positions)
    held_days = int(positions[:-1].sum())
    assert trips["days"].sum() == held_days
    assert len(trips) == (regime.trades(positions[:-1]) + 1) // 2
    # growth = the trips, times a day of cash interest for each day out, times the exit costs
    days_out = len(curve) - 1 - held_days
    exits = len(trips) - (1 if positions[-2] == 1 else 0)
    rebuilt = np.prod(1 + trips["return"]) * (1 + 0.04 / 365) ** days_out * 0.999 ** exits
    assert curve.iloc[-1] / curve.iloc[0] == pytest.approx(rebuilt, rel=1e-10)


def test_against_the_filter_by_hand():
    test = toy(prices=[100, 101, 102, 103, 104, 105, 106, 107, 108, 109],
               averages=[90, 90, 90, 90, 90, 90, 200, 90, 90, 90])
    probs = np.array([0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.40, 0.57, 0.58, 0.59])
    #                 day:  0  1  2  3  4  5  6  7  8  placeholder
    positions = np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 0])
    the_filter = np.array([1, 1, 1, 1, 1, 1, 1, 0, 1, 0])
    result = evaluate.against_the_filter(test, probs, positions, the_filter, 3)
    # from day 3 on: bought on day 4, sold on day 6 (when the price was under its average), bought on day 8
    assert result["switches"] == [
        {"day": "2022-01-05", "to": "BTC", "probability": 0.54, "above_average": True},
        {"day": "2022-01-07", "to": "cash", "probability": 0.40, "above_average": False},
        {"day": "2022-01-09", "to": "BTC", "probability": 0.58, "above_average": True}]
    # held differently from the filter on day 3 and on day 6: two separate stretches
    assert result["days_held_differently"] == 2 and result["stretches"] == 2
    assert (result["first_day"], result["last_day"]) == ("2022-01-04", "2022-01-07")
    assert result["held_by_the_rules"] == "cash"
    assert result["btc_return_from_first_to_last"] == pytest.approx(107 / 103 - 1)

    same = evaluate.against_the_filter(test, probs, the_filter, the_filter, 3)
    assert same["days_held_differently"] == 0 and same["stretches"] == 0 and "first_day" not in same
    assert [s["day"] for s in same["switches"]] == ["2022-01-08", "2022-01-09"]

    # a sale decided on day 3 itself (the freeze date) is the first switch since the freeze
    sold_at_once = np.array([1, 1, 1, 0, 0, 1, 1, 0, 1, 0])
    result = evaluate.against_the_filter(test, probs, sold_at_once, the_filter, 3)
    assert [s["day"] for s in result["switches"]] == ["2022-01-04", "2022-01-06", "2022-01-08",
                                                      "2022-01-09"]
    assert result["switches"][0] == {"day": "2022-01-04", "to": "cash", "probability": 0.53,
                                     "above_average": True}
    assert result["days_held_differently"] == 2 and result["stretches"] == 1     # days 3 and 4
    assert (result["first_day"], result["last_day"]) == ("2022-01-04", "2022-01-05")
    assert result["btc_return_from_first_to_last"] == pytest.approx(105 / 103 - 1)

    one_stretch = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 0])        # out on days 4, 5 and 6 only
    result = evaluate.against_the_filter(test, probs, one_stretch, the_filter, 3)
    assert result["days_held_differently"] == 3 and result["stretches"] == 1
    assert (result["first_day"], result["last_day"]) == ("2022-01-05", "2022-01-07")
    assert result["btc_return_from_first_to_last"] == pytest.approx(107 / 104 - 1)


# ----------------------------------------------------- thresholds and nudging
def test_threshold_grid(walk, ran):
    test, probs, _ = walk
    grid = evaluate.threshold_grid(test, probs, FREEZE)
    assert len(grid) == 85
    assert list(grid.columns) == ["buy_above", "sell_below", "total_return", "sharpe",
                                  "max_drawdown", "since_freeze"]
    assert (grid["sell_below"] < grid["buy_above"]).all()
    assert sorted(grid["buy_above"].unique()) == [0.47, 0.48, 0.49, 0.50, 0.51, 0.52, 0.53, 0.54,
                                                  0.55, 0.56]
    assert sorted(grid["sell_below"].unique()) == [0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49,
                                                   0.50, 0.51]
    published = grid[(grid.buy_above == 0.51) & (grid.sell_below == 0.46)].iloc[0]
    expected = evaluate.two_windows(*ran, FREEZE)
    assert published["total_return"] == expected["tuned"]["total_return"]
    assert published["sharpe"] == expected["tuned"]["sharpe"]
    assert published["max_drawdown"] == expected["tuned"]["max_drawdown"]
    assert published["since_freeze"] == expected["since_freeze"]["total_return"]

    other = grid[(grid.buy_above == 0.55) & (grid.sell_below == 0.43)].iloc[0]
    curve, positions = regime.run_rules(test, probs, buy_above=0.55, sell_below=0.43)
    expected = evaluate.two_windows(curve, positions, FREEZE)
    assert other["total_return"] == expected["tuned"]["total_return"]
    assert other["since_freeze"] == expected["since_freeze"]["total_return"]
    assert other["total_return"] != published["total_return"]


def test_threshold_summary_by_hand():
    rows_of_grid = []
    for buy in (0.49, 0.50, 0.51, 0.52, 0.53):
        for sell in (0.44, 0.45, 0.46, 0.47, 0.48):
            rows_of_grid.append({"buy_above": buy, "sell_below": sell, "total_return": 0.10,
                                 "sharpe": 0.10, "max_drawdown": -0.5, "since_freeze": 0.0})
    grid = pd.DataFrame(rows_of_grid)

    def put(buy, sell, total, sharpe):
        here = (grid.buy_above == buy) & (grid.sell_below == sell)
        grid.loc[here, ["total_return", "sharpe"]] = [total, sharpe]

    put(0.51, 0.46, 2.00, 0.80)       # the published pair
    put(0.50, 0.46, 2.50, 0.70)       # one step away: more return, lower Sharpe
    put(0.52, 0.47, 1.50, 0.90)       # one step away: less return, higher Sharpe
    put(0.53, 0.46, 9.00, 3.00)       # two steps away: not a neighbour
    put(0.49, 0.44, 0.60, 0.05)
    result = evaluate.threshold_summary(grid, 0.60)
    assert result["count"] == 25 and result["neighbours"] == 8
    assert result["total_return"] == {
        "min": 0.10, "median": 0.10, "max": 9.00,
        "benchmarks": {"published": 2.00, "trend_only": 0.60},
        "versus_published": {"above": 2, "level": 1, "below": 22},
        "versus_trend_only": {"above": 4, "level": 1, "below": 20}}
    assert result["sharpe"]["versus_published"] == {"above": 2, "level": 1, "below": 22}
    assert result["sharpe"]["benchmarks"] == {"published": 0.80}
    assert result["neighbours_total_return"] == {
        "min": 0.10, "median": 0.10, "max": 2.50, "benchmarks": {"published": 2.00},
        "versus_published": {"above": 1, "level": 0, "below": 7}}
    assert result["neighbours_sharpe"] == {
        "min": 0.10, "median": 0.10, "max": 0.90, "benchmarks": {"published": 0.80},
        "versus_published": {"above": 1, "level": 0, "below": 7}}


def test_nudged_prices_differ_by_about_the_size_asked_for(market):
    btc, _ = market
    for scale in (1e-10, 1e-4):
        copy = evaluate.nudged(btc, np.random.default_rng(0), scale)
        ratio = copy["Close"] / btc["Close"] - 1
        assert (ratio != 0).mean() > 0.99
        assert ratio.abs().max() < 10 * scale
        assert 0.5 * scale < ratio.std() < 2 * scale
        assert copy["Volume"].equals(btc["Volume"])
    assert btc["Close"].equals(made_up_prices()[0]["Close"])      # the original is untouched


def test_nudged_runs(market, walk, ran):
    btc, vix = market
    _, probs, _ = walk
    curve, positions = ran
    published = evaluate.two_windows(curve, positions, FREEZE)["tuned"]["total_return"]

    def run(scale, draw):
        return evaluate.nudged_run(btc, vix, FREEZE, scale, draw, probs, positions)

    tiny = run(1e-10, 0)
    assert tiny == {"scale": 1e-10, "draw": 0, "total_return": pytest.approx(published, rel=1e-6),
                    "largest_probability_change": 0.0, "days_with_a_different_position": 0}
    assert tiny["total_return"] != published              # the money moves in its tenth digit

    large, again, other = run(1e-3, 0), run(1e-3, 0), run(1e-3, 1)
    assert large == again                                 # the same draw gives the same prices
    assert large["largest_probability_change"] > 0.001    # a change this size reaches the model
    assert large["days_with_a_different_position"] > 0
    assert other["total_return"] != large["total_return"]   # another draw, other prices
    assert large["total_return"] != pytest.approx(published, rel=1e-3)
    by_hand = regime.prepare(evaluate.nudged(btc, np.random.default_rng([0, 3]), 1e-3), vix)
    test, by_hand_probs, _ = regime.walk_forward(by_hand)
    by_hand_curve, by_hand_positions = regime.run_rules(test, by_hand_probs)
    assert large["total_return"] == evaluate.two_windows(by_hand_curve, by_hand_positions,
                                                         FREEZE)["tuned"]["total_return"]
    assert large["largest_probability_change"] == np.abs(by_hand_probs - probs).max()
    assert large["days_with_a_different_position"] == (by_hand_positions != positions).sum()


def test_nudge_summary_by_hand():
    rows = [{"scale": 1e-4, "draw": 0, "total_return": 1.5, "largest_probability_change": 0.02,
             "days_with_a_different_position": 12},
            {"scale": 1e-10, "draw": 0, "total_return": 2.0, "largest_probability_change": 0.0,
             "days_with_a_different_position": 0},
            {"scale": 1e-4, "draw": 1, "total_return": 2.5, "largest_probability_change": 0.05,
             "days_with_a_different_position": 1},
            {"scale": 1e-4, "draw": 2, "total_return": 2.0, "largest_probability_change": 0.001,
             "days_with_a_different_position": 0},
            {"scale": 1e-10, "draw": 1, "total_return": 2.0, "largest_probability_change": 0.0,
             "days_with_a_different_position": 0}]
    # at 1e-4: two runs changed a position (one ahead of 2.1, one behind); the third did not,
    # and its 2.0 is not counted as behind although it is below 2.1. Nor is an unchanged run
    # counted as ahead: at 1e-10 both runs sit above a published 1.9 and neither changed.
    def ahead_and_behind(published):
        return [(entry["of_those_ahead_of_published"], entry["of_those_behind_published"])
                for entry in evaluate.nudge_summary(rows, published)]

    assert ahead_and_behind(1.9) == [(0, 0), (1, 1)]
    assert ahead_and_behind(1.4) == [(0, 0), (2, 0)]         # both changed runs are ahead of 1.4
    assert ahead_and_behind(2.6) == [(0, 0), (0, 2)]         # and both are behind 2.6
    assert evaluate.nudge_summary(rows, 2.1) == [
        {"relative_size": 1e-10, "runs": 2, "total_return": {"min": 2.0, "median": 2.0, "max": 2.0},
         "largest_probability_change": 0.0, "runs_with_a_different_position": 0,
         "of_those_ahead_of_published": 0, "of_those_behind_published": 0},
        {"relative_size": 1e-4, "runs": 3, "total_return": {"min": 1.5, "median": 2.0, "max": 2.5},
         "largest_probability_change": 0.05, "runs_with_a_different_position": 2,
         "of_those_ahead_of_published": 1, "of_those_behind_published": 1}]
    assert evaluate.nudge_summary([], 2.0) == []
    assert evaluate.NUDGES == (1e-10, 1e-5, 1e-4)


# ------------------------------------------------------------------- reruns
def test_random_pairs_are_distinct_and_the_same_every_time():
    pairs = evaluate.random_pairs(200)
    assert pairs == evaluate.random_pairs(200)
    assert len(set(pairs)) == 200
    assert all(0 <= seed < 100 and 0 <= phase < 60 for seed, phase in pairs)
    assert len({seed for seed, _ in pairs}) > 60 and len({phase for _, phase in pairs}) > 50
    small = evaluate.random_pairs(6, seeds=2, phases=3)
    assert sorted(small) == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]


def test_rerun_with_another_seed_and_start_day(data, walk, ran):
    test, probs, _ = walk
    _, positions = ran
    f = evaluate.freeze_position(test.index, FREEZE)

    row, kept = evaluate.rerun(data, FREEZE, positions, 42, 0, 16, True)
    expected = evaluate.two_windows(*ran, FREEZE)
    assert (row["seed"], row["phase"]) == (42, 0)
    assert row["total_return"] == expected["tuned"]["total_return"]
    assert row["since_freeze"] == expected["since_freeze"]["total_return"]
    assert row["days_position_differs"] == 0.0
    assert kept["curve"].equals(ran[0]) and np.array_equal(kept["probs"], probs)

    row, kept = evaluate.rerun(data, FREEZE, positions, 7, 13, 29, True)
    other_test, other_probs, _ = regime.walk_forward(data, seed=7, phase=13)
    curve, other_positions = regime.run_rules(other_test, other_probs)
    expected = evaluate.two_windows(curve, other_positions, FREEZE)
    for key in ("total_return", "sharpe", "max_drawdown", "trades", "days_in_btc"):
        assert row[key] == expected["tuned"][key], key
    assert row["since_freeze"] == expected["since_freeze"]["total_return"]
    no_cash = evaluate.two_windows(*regime.run_rules(other_test, other_probs, cash_rate=0.0), FREEZE)
    assert row["total_return_no_cash"] == no_cash["tuned"]["total_return"] < row["total_return"]
    assert row["auc_tuned"] == evaluate.forecast_skill(other_test, other_probs, 0, f)["auc"]
    assert row["auc_since"] == evaluate.forecast_skill(other_test, other_probs, f, len(test))["auc"]
    assert row["days_position_differs"] == pytest.approx(np.mean(other_positions[:-1] != positions[:-1]))
    assert 0 < row["days_position_differs"] < 0.5
    assert kept["curve"].equals(curve) and np.array_equal(kept["probs"], other_probs)

    # the earlier window: 2018 to 2020, the same seed, its own refit cycle started on day 29
    early_test, early_probs, early_refits = regime.walk_forward(
        data[data.index < "2021-01-01"], test_start="2018-01-01", seed=7, phase=29)
    assert early_test.index[0] == pd.Timestamp("2018-01-01")
    assert early_test.index[-1] == pd.Timestamp("2020-12-31")
    assert early_refits[1][0] == pd.Timestamp("2018-01-30")
    early_curve, early_positions = regime.run_rules(early_test, early_probs)
    expected = evaluate.whole_window(early_curve, early_positions)
    for key in ("total_return", "sharpe", "max_drawdown", "trades", "days_in_btc"):
        assert row[f"earlier_{key}"] == expected[key], key
    assert row["earlier_total_return_no_cash"] == regime.measures(
        regime.run_rules(early_test, early_probs, cash_rate=0.0)[0])["total_return"]
    assert row["earlier_total_return_no_cash"] < row["earlier_total_return"]
    assert row["earlier_auc"] == evaluate.forecast_skill(early_test, early_probs, 0, len(early_test))["auc"]
    assert kept["earlier_curve"].equals(early_curve)
    assert row["earlier_total_return"] != row["total_return"]
    # the earlier window's start day is its own: the same tuned run with another one
    moved, _ = evaluate.rerun(data, FREEZE, positions, 7, 13, 13)
    assert moved["total_return"] == row["total_return"]
    assert moved["earlier_total_return"] != row["earlier_total_return"]
    assert list(row) == ["seed", "phase"] + evaluate.MAIN_COLUMNS + evaluate.EARLIER_COLUMNS

    # with copies: the same run against copies of its own forecasts, and the window from 2017
    full, _ = evaluate.rerun(data, FREEZE, positions, 7, 13, 29, False, True)
    assert list(full) == ["seed", "phase"] + evaluate.MAIN_COLUMNS + evaluate.EARLIER_COLUMNS \
        + evaluate.PAIR_COLUMNS
    assert {key: full[key] for key in row} == row
    for key, value in evaluate.own_copies(early_test, early_probs).items():
        assert full[f"earlier_copies_{key}"] == value, key
    long_test, long_probs, long_refits = regime.walk_forward(
        data[data.index < "2021-01-01"], test_start="2017-01-01", seed=7, phase=29)
    assert long_test.index[0] == pd.Timestamp("2017-01-01") and len(long_test) == 1461
    assert long_refits[1][0] == pd.Timestamp("2017-01-30")
    long_curve, long_positions = regime.run_rules(long_test, long_probs)
    for key, value in evaluate.whole(long_curve, long_positions).items():
        assert full[f"longer_{key}"] == value, key
    assert full["longer_first_year_days_in_btc"] == int(long_positions[:364].sum())
    assert full["longer_first_year_highest_probability"] == long_probs[:365].max()
    assert full["longer_auc"] == evaluate.forecast_skill(long_test, long_probs, 0, 1461)["auc"]
    for key, value in evaluate.own_copies(long_test, long_probs).items():
        assert full[f"longer_copies_{key}"] == value, key
    assert full["longer_total_return"] != full["earlier_total_return"]
    assert full["longer_copies_total_return"] != full["earlier_copies_total_return"]

    plain, nothing = evaluate.rerun(data, FREEZE, positions, 7, 13)
    assert nothing == {} and "earlier_total_return" not in plain
    assert plain == {key: row[key] for key in plain}
    assert list(plain) == ["seed", "phase"] + evaluate.MAIN_COLUMNS


def double(x, y):
    return 2 * x + y


def test_run_many_keeps_the_order_with_one_process_or_several():
    tasks = [(double, (k, 1)) for k in range(7)] + [(max, (3, 9))]
    assert evaluate.run_many(tasks, 1) == [1, 3, 5, 7, 9, 11, 13, 9]
    assert evaluate.run_many(tasks, 3) == [1, 3, 5, 7, 9, 11, 13, 9]
    assert evaluate.run_many([], 3) == []
    assert evaluate.run_many(tasks[:1], 3) == [1]


def test_reruns_in_several_processes_give_the_same_numbers_as_in_one(market, data, walk, ran):
    btc, vix = market
    _, probs, _ = walk
    _, positions = ran
    short = data[data.index <= "2021-03-31"]
    tasks = [(evaluate.refitted_daily, (short, "2021-02-15")),
             (evaluate.rerun, (data, FREEZE, positions, 7, 13)),
             (evaluate.rerun, (data, FREEZE, positions, 3, 5, 5, True, True)),
             (evaluate.nudged_run, (btc, vix, FREEZE, 1e-4, 1, probs, positions))]
    one, several = evaluate.run_many(tasks, 1), evaluate.run_many(tasks, 3)
    assert one[0] == several[0] and one[3] == several[3]
    for (row, kept), (other_row, other_kept) in zip(one[1:3], several[1:3]):
        assert row == other_row and set(kept) == set(other_kept)
        for key in kept:
            assert np.array_equal(np.asarray(kept[key]), np.asarray(other_kept[key]))


def test_default_jobs_leaves_cores_free(monkeypatch):
    for cores, expected in ((1, 1), (2, 1), (4, 2), (10, 8), (14, 8), (None, 1)):
        monkeypatch.setattr(evaluate.os, "cpu_count", lambda cores=cores: cores)
        assert evaluate.default_jobs() == expected


def test_first_days_by_hand():
    test = toy(prices=[100, 110, 121, 100, 150, 300], averages=[90] * 6)
    probs = np.array([0.40, 0.45, 0.50, 0.70, 0.48, 0.99])
    curve = pd.Series([10000.0, 10001, 10002, 10003, 15000, 30000], index=test.index)
    positions = np.array([0, 0, 0, 1, 1, 0])          # bought on day 3: held on days 4 and 5
    # the first four days: days 0 to 3. Nothing was held on any of them, though the buy
    # was decided on the last of them, and that day's probability is the highest
    assert evaluate.first_days(test, probs, curve, positions, 4) == {
        "days": 4, "days_in_btc": 0, "highest_probability": 0.70,
        "rules": pytest.approx(10003 / 10000 - 1), "buy_and_hold": pytest.approx(0.0)}
    # the first five days: BTC was held on day 4
    assert evaluate.first_days(test, probs, curve, positions, 5) == {
        "days": 5, "days_in_btc": 1, "highest_probability": 0.70,
        "rules": pytest.approx(0.5), "buy_and_hold": pytest.approx(0.5)}
    assert evaluate.first_days(test, probs, curve, positions, 6)["days_in_btc"] == 2
    assert evaluate.first_days(test, probs, curve, positions, 6)["highest_probability"] == 0.99


def test_days_before():
    index = pd.date_range("2017-01-01", "2020-12-31")
    assert evaluate.days_before(index, "2018-01-01") == 365      # 1 January 2018 is not one of them
    assert evaluate.days_before(index, "2017-01-01") == 0
    assert evaluate.days_before(index, "2017-01-02") == 1
    assert evaluate.days_before(index, "2030-01-01") == len(index) == 1461


def test_the_published_seed_on_earlier_days(data):
    early = evaluate.earlier_days(data)
    for start, days, day in (("2018-01-01", 1096, 16), ("2017-01-01", 1461, 21)):
        test, probs, refits, carried, runs = evaluate.published_on_earlier_days(early, start)
        assert len(test) == days and carried == day == days % 60
        by_hand = regime.walk_forward(early, test_start=start, phase=day)
        assert np.array_equal(probs, by_hand[1]) and refits == by_hand[2]
        assert refits[-1][0] + pd.Timedelta(days=60) == pd.Timestamp("2021-01-01")
        expected = evaluate.simple_rules(test, probs)
        restarted = regime.walk_forward(early, test_start=start)
        expected["rules_cycle_restarted"] = regime.run_rules(restarted[0], restarted[1])
        assert list(runs) == list(expected)
        for name in expected:
            assert runs[name][0].equals(expected[name][0]), (start, name)
        assert not runs["rules"][0].equals(runs["rules_cycle_restarted"][0])
    assert evaluate.LONGER_START == "2017-01-01"


def test_copies_and_longer_summaries_by_hand():
    table = pd.DataFrame({
        "earlier_copies_total_return": [0.10, 0.30, 0.20], "earlier_copies_sharpe": [0.15, 0.35, 0.25],
        "earlier_copies_max_drawdown": [0.50, 0.70, 0.60], "earlier_copies_days_in_btc": [0.2, 0.3, 0.4],
        "longer_copies_total_return": [0.60, 0.40, 0.50], "longer_copies_sharpe": [0.65, 0.45, 0.55],
        "longer_copies_max_drawdown": [0.55, 0.75, 0.65], "longer_copies_days_in_btc": [0.1, 0.2, 0.3],
        "longer_total_return": [1.0, 2.0, 30.0], "longer_sharpe": [0.5, 1.0, 1.6],
        "longer_max_drawdown": [-0.5, -0.4, -0.3], "longer_days_in_btc": [0.1, 0.2, 0.3],
        "longer_first_year_days_in_btc": [0, 0, 7], "longer_auc": [0.49, 0.50, 0.54],
        "longer_first_year_highest_probability": [0.50, 0.505, 0.52]})
    assert evaluate.copies_summary(table, "earlier") == {
        "total_return": {"min": 0.10, "median": 0.20, "max": 0.30},
        "sharpe": {"min": 0.15, "median": 0.25, "max": 0.35},
        "max_drawdown": {"min": 0.50, "median": 0.60, "max": 0.70},
        "days_in_btc": {"min": 0.2, "median": 0.3, "max": 0.4}}
    rows = {"rules": {"total_return": 1.5, "sharpe": 0.9, "max_drawdown": -0.45},
            "trend_only": {"total_return": 26.0, "sharpe": 1.59, "max_drawdown": -0.7},
            "buy_and_hold": {"total_return": 28.0, "sharpe": 1.46}}
    result = evaluate.longer_summary(table, rows)
    assert result["count"] == 3 and result["bought_in_the_first_year"] == 1
    assert result["most_days_held_in_the_first_year"] == 7
    assert result["highest_probability_in_the_first_year"] == {"min": 0.50, "median": 0.505,
                                                               "max": 0.52}
    assert result["total_return"]["benchmarks"] == {"published": 1.5, "trend_only": 26.0,
                                                    "buy_and_hold": 28.0}
    assert result["total_return"]["versus_trend_only"] == {"above": 1, "level": 0, "below": 2}
    assert result["total_return"]["versus_buy_and_hold"] == {"above": 1, "level": 0, "below": 2}
    assert result["total_return"]["versus_published"] == {"above": 2, "level": 0, "below": 1}
    assert result["sharpe"]["benchmarks"] == {"published": 0.9, "trend_only": 1.59, "buy_and_hold": 1.46}
    assert result["sharpe"]["versus_trend_only"] == {"above": 1, "level": 0, "below": 2}
    assert result["sharpe"]["versus_buy_and_hold"] == {"above": 1, "level": 0, "below": 2}
    assert result["max_drawdown"]["benchmarks"] == {"published": -0.45, "trend_only": -0.7}
    assert result["max_drawdown"]["versus_trend_only"] == {"above": 3, "level": 0, "below": 0}
    assert result["days_in_btc"] == {"min": 0.1, "median": 0.2, "max": 0.3}
    assert result["auc"] == {"min": 0.49, "median": 0.50, "max": 0.54}
    assert result["own_copies"] == evaluate.copies_summary(table, "longer")
    assert result["own_copies"]["total_return"] == {"min": 0.40, "median": 0.50, "max": 0.60}


# --------------------------------------------------------- the comparison tables
def test_table_summary_by_hand():
    table = pd.DataFrame({
        "total_return": [0.50, 1.00, 2.00, 0.10],
        "sharpe": [0.40, 0.90, 1.10, 0.20],
        "max_drawdown": [-0.30, -0.20, -0.50, -0.70],
        "days_in_btc": [0.30, 0.32, 0.34, 0.36],
        "since_freeze": [0.05, 0.05 + 1e-15, -0.02, 0.09],
        "total_return_no_cash": [0.40, 0.90, 1.80, 0.00]})
    rows = {"rules": {"tuned": {"total_return": 1.00, "sharpe": 0.90, "max_drawdown": -0.20},
                      "since_freeze": {"total_return": 0.09}},
            "trend_only": {"tuned": {"total_return": 0.80, "sharpe": 0.50, "max_drawdown": -0.40},
                           "since_freeze": {"total_return": 0.05}},
            "buy_and_hold": {"tuned": {"total_return": 0.30, "sharpe": 0.95}},
            "rules_if_cash_earned_nothing": {"tuned": {"total_return": 0.85}},
            "trend_only_if_cash_earned_nothing": {"tuned": {"total_return": 0.45}}}
    result = evaluate.table_summary(table, rows)
    assert result["count"] == 4
    assert result["total_return"] == {
        "min": 0.10, "median": 0.75, "max": 2.00,
        "benchmarks": {"published": 1.00, "trend_only": 0.80, "buy_and_hold": 0.30},
        "versus_published": {"above": 1, "level": 1, "below": 2},
        "versus_trend_only": {"above": 2, "level": 0, "below": 2},
        "versus_buy_and_hold": {"above": 3, "level": 0, "below": 1}}
    assert result["sharpe"]["benchmarks"] == {"published": 0.90, "trend_only": 0.50,
                                              "buy_and_hold": 0.95}
    assert result["sharpe"]["versus_published"] == {"above": 1, "level": 1, "below": 2}
    assert result["sharpe"]["versus_trend_only"] == {"above": 2, "level": 0, "below": 2}
    assert result["sharpe"]["versus_buy_and_hold"] == {"above": 1, "level": 0, "below": 3}
    assert result["max_drawdown"]["benchmarks"] == {"published": -0.20, "trend_only": -0.40}
    assert result["max_drawdown"]["versus_published"] == {"above": 0, "level": 1, "below": 3}
    assert result["max_drawdown"]["versus_trend_only"] == {"above": 2, "level": 0, "below": 2}
    assert result["days_in_btc"] == pytest.approx({"min": 0.30, "median": 0.33, "max": 0.36})
    assert result["since_freeze"]["benchmarks"] == {"published": 0.09, "trend_only": 0.05}
    # two runs end exactly where the trend filter does, to within rounding
    assert result["since_freeze"]["versus_trend_only"] == {"above": 1, "level": 2, "below": 1}
    assert result["since_freeze"]["versus_published"] == {"above": 0, "level": 1, "below": 3}
    # with nothing paid on cash, every benchmark that sits in cash loses its interest too
    assert result["total_return_no_cash"]["benchmarks"] == {
        "published": 0.85, "trend_only": 0.45, "buy_and_hold": 0.30}
    assert result["total_return_no_cash"]["versus_published"] == {"above": 2, "level": 0, "below": 2}
    assert result["total_return_no_cash"]["versus_trend_only"] == {"above": 2, "level": 0, "below": 2}
    assert result["total_return_no_cash"]["versus_buy_and_hold"] == {"above": 3, "level": 0, "below": 1}


def test_earlier_summary_by_hand():
    table = pd.DataFrame({
        "earlier_total_return": [0.50, 1.00, 2.00, 0.10],
        "earlier_sharpe": [0.40, 0.90, 1.10, 0.20],
        "earlier_max_drawdown": [-0.30, -0.20, -0.50, -0.70],
        "earlier_days_in_btc": [0.30, 0.32, 0.34, 0.36],
        "earlier_total_return_no_cash": [0.40, 0.90, 1.80, 0.00],
        "total_return": [9.0, 9.0, 9.0, 9.0]})
    rows = {"rules": {"total_return": 0.50, "sharpe": 0.95, "max_drawdown": -0.60},
            "trend_only": {"total_return": 0.80, "sharpe": 0.30, "max_drawdown": -0.25},
            "buy_and_hold": {"total_return": 1.50, "sharpe": 0.50},
            "rules_if_cash_earned_nothing": {"total_return": 0.35},
            "trend_only_if_cash_earned_nothing": {"total_return": 0.95}}
    result = evaluate.earlier_summary(table, rows)
    assert result["count"] == 4
    assert result["total_return"] == {
        "min": 0.10, "median": 0.75, "max": 2.00,
        "benchmarks": {"published": 0.50, "trend_only": 0.80, "buy_and_hold": 1.50},
        "versus_published": {"above": 2, "level": 1, "below": 1},
        "versus_trend_only": {"above": 2, "level": 0, "below": 2},
        "versus_buy_and_hold": {"above": 1, "level": 0, "below": 3}}
    assert result["sharpe"]["benchmarks"] == {"published": 0.95, "trend_only": 0.30,
                                              "buy_and_hold": 0.50}
    assert result["sharpe"]["versus_published"] == {"above": 1, "level": 0, "below": 3}
    assert result["sharpe"]["versus_trend_only"] == {"above": 3, "level": 0, "below": 1}
    assert result["sharpe"]["versus_buy_and_hold"] == {"above": 2, "level": 0, "below": 2}
    assert result["max_drawdown"]["benchmarks"] == {"published": -0.60, "trend_only": -0.25}
    assert result["max_drawdown"]["versus_published"] == {"above": 3, "level": 0, "below": 1}
    assert result["max_drawdown"]["versus_trend_only"] == {"above": 1, "level": 0, "below": 3}
    assert result["days_in_btc"] == pytest.approx({"min": 0.30, "median": 0.33, "max": 0.36})
    assert result["total_return_no_cash"]["benchmarks"] == {
        "published": 0.35, "trend_only": 0.95, "buy_and_hold": 1.50}
    assert result["total_return_no_cash"]["versus_published"] == {"above": 3, "level": 0, "below": 1}
    assert result["total_return_no_cash"]["versus_trend_only"] == {"above": 1, "level": 0, "below": 3}
    assert result["total_return_no_cash"]["versus_buy_and_hold"] == {"above": 1, "level": 0, "below": 3}


def test_score_summary_by_hand():
    scores = [0.48, 0.52, 0.56, 0.60]
    assert evaluate.score_summary(scores, {"low": 0.45, "high": 0.55}) == {
        "min": 0.48, "median": 0.54, "max": 0.60,
        "benchmarks": {"top_of_shifted_range": 0.55, "bottom_of_shifted_range": 0.45},
        "versus_top_of_shifted_range": {"above": 2, "level": 0, "below": 2},
        "versus_bottom_of_shifted_range": {"above": 4, "level": 0, "below": 0}}
    assert evaluate.score_summary(scores, None) == {"min": 0.48, "median": 0.54, "max": 0.60}


# -------------------------------------------------------------- the whole run
PAIRS = [(3, 5), (42, 0), (7, 20), (42, 16)]


@pytest.fixture(scope="module")
def evaluated(market):
    btc, vix = market
    lines = []
    summary, tables, curves = evaluate.evaluate(
        btc, vix, seeds=[0, 1, 42], phases=[0, 1, 7], pairs=PAIRS, nudge_runs=1, daily=False,
        freeze=FREEZE, jobs=1, log=lines.append)
    return summary, tables, curves, lines


@pytest.fixture(scope="module")
def early(data):
    """(test rows, probabilities, refits) of the published seed on 2018 to 2020, calendar carried back."""
    return regime.walk_forward(evaluate.earlier_days(data), test_start="2018-01-01", phase=16)


def test_evaluate_main_rows(evaluated, walk, ran):
    summary, tables, curves, lines = evaluated
    test, probs, refits = walk
    curve, positions = ran
    f = evaluate.freeze_position(test.index, FREEZE)
    assert summary["data"] == {
        "first_day": "2015-07-20", "last_day": "2023-12-31", "test_start": "2021-01-01",
        "freeze_date": FREEZE, "days_tuned": f, "days_since_freeze": len(test) - 1 - f,
        "refits": len(refits),
        "btc_close": {"test_start": test["BTC"].iloc[0], "freeze_date": test["BTC"].iloc[f],
                      "last_day": test["BTC"].iloc[-1]}}
    runs = evaluate.simple_rules(test, probs)
    assert set(summary["rows"]) == set(runs)                 # no daily refit was asked for
    for name, (c, p) in runs.items():
        assert summary["rows"][name] == evaluate.two_windows(c, p, FREEZE), name
        assert curves["tuned"][name].equals(c)
    assert summary["rows"]["rules"] == evaluate.two_windows(curve, positions, FREEZE)
    cash = summary["rows"]["cash"]
    assert cash["tuned"]["total_return"] == pytest.approx((1 + 0.04 / 365) ** f - 1, rel=1e-9)
    assert cash["tuned"]["days_in_btc"] == 0.0 and cash["tuned"]["trades"] == 0
    assert summary["rows"]["buy_and_hold"]["tuned"]["total_return"] == pytest.approx(
        test["BTC"].iloc[f] / test["BTC"].iloc[0] - 1)
    assert summary["rows"]["buy_and_hold"]["since_freeze"]["days_in_btc"] == 1.0
    totals = {name: summary["rows"][name]["tuned"]["total_return"] for name in summary["rows"]}
    assert len(set(totals.values())) == len(totals)             # the variants really differ
    assert lines[0] == "the published run and the simple alternatives"


def test_evaluate_earlier_window(evaluated, data, early):
    summary, tables, curves, _ = evaluated
    test, probs, refits = early
    result = summary["earlier"]
    assert (result["first_day"], result["last_day"]) == ("2018-01-01", "2020-12-31")
    assert result["days"] == len(test) - 1 == 1095 and result["refits"] == len(refits) == 19
    assert result["carried_back_phase"] == 16
    assert result["first_refit_on_the_published_calendar"] == "2018-01-17"
    assert result["first_training_rows"] == len(regime.training_rows(data, test.index[0]))
    assert result["first_training_rows"] == (data.index <= "2017-07-01").sum()

    _, _, _, _, runs = evaluate.published_on_earlier_days(evaluate.earlier_days(data), "2018-01-01")
    assert set(result["rows"]) == set(runs)
    for name, (c, p) in runs.items():
        assert result["rows"][name] == evaluate.whole_window(c, p), name
        assert curves["earlier"][name].equals(c)
    assert result["rows"]["rules"] == evaluate.whole_window(*regime.run_rules(test, probs))
    # "as published" there is the calendar carried back, not the cycle restarted on 1 January 2018
    assert result["rows"]["rules"] != result["rows"]["rules_cycle_restarted"]
    assert result["rows"]["buy_and_hold"]["total_return"] == pytest.approx(
        test["BTC"].iloc[-1] / test["BTC"].iloc[0] - 1)

    shifts = evaluate.shifted_forecasts(test, probs, evaluate.whole)
    assert result["shifted_forecasts"] == evaluate.shift_summary(
        shifts, result["rows"]["rules"], result["rows"]["trend_only"])
    assert result["shifted_forecasts"]["shifts"] == len(test) - 59

    assert summary["forecast_skill"]["earlier"] == evaluate.forecast_skill(test, probs, 0, len(test))
    assert summary["forecast_skill"]["earlier"]["days"] == 1096
    assert summary["forecast_skill"]["earlier_with_shifted_forecasts"] == evaluate.shifted_auc(
        test, probs, 0, len(test))


def test_evaluate_the_same_window_started_a_year_sooner(evaluated, data):
    summary, _, _, _ = evaluated
    longer = summary["earlier"]["one_year_longer"]
    early = evaluate.earlier_days(data)
    test, probs, refits, carried, runs = evaluate.published_on_earlier_days(early, "2017-01-01")
    assert carried == 21 and test.index[364] == pd.Timestamp("2017-12-31")
    assert longer["first_day"] == "2017-01-01" and longer["days"] == 1460
    assert longer["carried_back_phase"] == 21
    assert longer["first_training_rows"] == len(regime.training_rows(data, test.index[0]))
    assert set(longer["rows"]) == set(runs)
    for name, (c, p) in runs.items():
        assert longer["rows"][name] == evaluate.whole_window(c, p), name
    assert longer["rows"]["rules"] != longer["rows"]["rules_cycle_restarted"]
    assert longer["shifted_forecasts"] == evaluate.shift_summary(
        evaluate.shifted_forecasts(test, probs, evaluate.whole), longer["rows"]["rules"],
        longer["rows"]["trend_only"])
    assert longer["shifted_forecasts"]["shifts"] == 1461 - 59
    skill = summary["forecast_skill"]
    assert skill["longer"] == evaluate.forecast_skill(test, probs, 0, 1461)
    assert skill["longer_with_shifted_forecasts"] == evaluate.shifted_auc(test, probs, 0, 1461)

    curve, positions = runs["rules"]
    refit_days = [day for day, _ in refits if day < pd.Timestamp("2018-01-01")]
    assert longer["first_year"] == {
        **evaluate.first_days(test, probs, curve, positions, 365),
        "refits": [{"day": day.strftime("%Y-%m-%d"),
                    "training_rows": len(regime.training_rows(data, day))} for day in refit_days]}
    assert longer["first_year"]["days"] == 365
    assert [refit["day"] for refit in longer["first_year"]["refits"]] == [
        "2017-01-01", "2017-01-22", "2017-03-23", "2017-05-22", "2017-07-21", "2017-09-19",
        "2017-11-18"]
    assert longer["first_year"]["refits"][0]["training_rows"] == longer["first_training_rows"]
    sizes = [refit["training_rows"] for refit in longer["first_year"]["refits"]]
    assert sizes == sorted(sizes) and sizes[-1] > sizes[0]


def test_evaluate_seed_phase_and_pair_tables(evaluated, data, walk, ran, early):
    summary, tables, curves, _ = evaluated
    test, probs, _ = walk
    _, positions = ran
    tuned = summary["rows"]["rules"]["tuned"]
    since = summary["rows"]["rules"]["since_freeze"]
    early_rows = summary["earlier"]["rows"]
    seeds, phases, pairs = tables["seeds"], tables["phases"], tables["random_pairs"]
    assert list(seeds["seed"]) == [0, 1, 42] and list(phases["phase"]) == [0, 1, 7]
    assert list(zip(pairs["seed"], pairs["phase"])) == PAIRS
    columns = evaluate.MAIN_COLUMNS + evaluate.EARLIER_COLUMNS
    assert list(seeds.columns) == ["seed"] + columns and list(phases.columns) == ["phase"] + columns
    assert list(pairs.columns) == ["seed", "phase"] + columns + evaluate.PAIR_COLUMNS

    # the published seed, start day 0 and the pair (42, 0) are the published run on the tuned days
    for row in (seeds[seeds.seed == 42].iloc[0], phases[phases.phase == 0].iloc[0], pairs.iloc[1]):
        assert row["total_return"] == tuned["total_return"]
        assert row["sharpe"] == tuned["sharpe"]
        assert row["max_drawdown"] == tuned["max_drawdown"]
        assert row["trades"] == tuned["trades"]
        assert row["days_in_btc"] == tuned["days_in_btc"]
        assert row["since_freeze"] == since["total_return"]
        assert row["total_return_no_cash"] \
            == summary["rows"]["rules_if_cash_earned_nothing"]["tuned"]["total_return"]
        assert row["auc_tuned"] == summary["forecast_skill"]["tuned"]["auc"]
        assert row["auc_since"] == summary["forecast_skill"]["since_freeze"]["auc"]
        assert row["days_position_differs"] == 0.0
    # in 2018 to 2020: each seed runs on the published calendar (day 16); each start day is
    # its own day there too, so start day 0 is the cycle restarted on 1 January 2018
    published_early = seeds[seeds.seed == 42].iloc[0]
    assert published_early["earlier_total_return"] == early_rows["rules"]["total_return"]
    assert published_early["earlier_max_drawdown"] == early_rows["rules"]["max_drawdown"]
    assert published_early["earlier_total_return_no_cash"] \
        == early_rows["rules_if_cash_earned_nothing"]["total_return"]
    assert published_early["earlier_auc"] == summary["forecast_skill"]["earlier"]["auc"]
    for row in (phases[phases.phase == 0].iloc[0], pairs.iloc[1]):
        assert row["earlier_total_return"] == early_rows["rules_cycle_restarted"]["total_return"]
    assert pairs.iloc[3]["earlier_total_return"] == early_rows["rules"]["total_return"]   # (42, 16)
    assert pairs.iloc[3]["total_return"] != tuned["total_return"]

    # the other rows are what rerun() gives for that seed and those start days
    cases = [(seeds.iloc[1], 1, 0, 16, False), (phases.iloc[2], 42, 7, 7, False),
             (pairs.iloc[0], 3, 5, 5, True), (pairs.iloc[2], 7, 20, 20, True)]
    for row, seed, phase, earlier_phase, copies in cases:
        expected, _ = evaluate.rerun(data, FREEZE, positions, seed, phase, earlier_phase, False, copies)
        assert set(expected) - {"seed", "phase"} <= set(row.index)
        for key, value in expected.items():
            if key in row.index:
                assert row[key] == value, (seed, phase, key)
        assert row["total_return"] != tuned["total_return"]
    assert curves["pairs_tuned"][1].equals(curves["tuned"]["rules"])
    assert curves["pairs_earlier"][3].equals(curves["earlier"]["rules"])
    assert len(curves["pairs_tuned"]) == len(curves["pairs_earlier"]) == 4
    assert curves["pairs_earlier"][0].iloc[-1] / 10000 - 1 == pytest.approx(pairs.earlier_total_return[0])

    skill = summary["forecast_skill"]
    for name, table in (("seeds", seeds), ("phases", phases), ("random_pairs", pairs)):
        for key, value in evaluate.table_summary(table, summary["rows"]).items():
            assert summary[name][key] == value, (name, key)
        assert summary[name]["auc_tuned"] == evaluate.score_summary(
            table.auc_tuned, skill["tuned_with_shifted_forecasts"])
        assert summary[name]["auc_since"] == evaluate.score_summary(
            table.auc_since, skill["since_freeze_with_shifted_forecasts"])
        assert summary[name]["earlier"] == {
            **evaluate.earlier_summary(table, early_rows),
            "auc": evaluate.score_summary(table.earlier_auc, skill["earlier_with_shifted_forecasts"])}
        assert "versus_top_of_shifted_range" in summary[name]["earlier"]["auc"]
    assert summary["seeds"]["count"] == 3 and summary["random_pairs"]["count"] == 4
    assert summary["seeds"]["days_position_differs"] == evaluate.spread(
        seeds.days_position_differs[seeds.seed != 42])
    assert "days_position_differs" not in summary["phases"]
    links = summary["random_pairs"]["rank_correlation_with_tuned_return"]
    assert links == {"earlier": evaluate.rank_link(pairs.total_return, pairs.earlier_total_return),
                     "since_freeze": evaluate.rank_link(pairs.total_return, pairs.since_freeze)}
    assert links["earlier"] != links["since_freeze"]
    # each pair against copies of its own forecasts, in both earlier windows
    assert summary["random_pairs"]["earlier_own_copies"] == evaluate.copies_summary(pairs, "earlier")
    assert summary["random_pairs"]["longer"] == evaluate.longer_summary(
        pairs, summary["earlier"]["one_year_longer"]["rows"])
    assert "earlier_own_copies" not in summary["seeds"] and "longer" not in summary["phases"]
    # the pair (42, 21) would be the published seed on the carried-back calendar from 2017;
    # here (42, 16) is: its 2018 window is the published one, its 2017 window is not
    assert pairs.iloc[3]["earlier_copies_total_return"] == pytest.approx(
        1 - summary["earlier"]["shifted_forecasts"]["total_return"]["versus_published"]["below"]
        / summary["earlier"]["shifted_forecasts"]["shifts"])


def test_evaluate_thresholds_skill_shifts_and_trades(evaluated, walk, ran):
    summary, tables, _, _ = evaluated
    test, probs, _ = walk
    curve, positions = ran
    f = evaluate.freeze_position(test.index, FREEZE)
    rows = summary["rows"]

    grid = tables["thresholds"]
    assert grid.equals(evaluate.threshold_grid(test, probs, FREEZE))
    assert summary["thresholds"] == evaluate.threshold_summary(
        grid, rows["trend_only"]["tuned"]["total_return"])
    assert summary["thresholds"]["count"] == 85 and summary["thresholds"]["neighbours"] == 8

    skill = summary["forecast_skill"]
    assert skill["tuned"] == evaluate.forecast_skill(test, probs, 0, f)
    assert skill["since_freeze"] == evaluate.forecast_skill(test, probs, f, len(test))
    assert skill["tuned_with_shifted_forecasts"] == evaluate.shifted_auc(test, probs, 0, f)
    assert skill["since_freeze_with_shifted_forecasts"] == evaluate.shifted_auc(test, probs, f, len(test))
    assert skill["since_freeze_with_shifted_forecasts"]["shifts"] == len(test) - f - 10 - 59
    assert skill["tuned"]["days"] == f
    assert skill["since_freeze"]["days"] == len(test) - f - 10

    shifts = evaluate.shifted_forecasts(test, probs, evaluate.tuned_and_since(FREEZE))
    assert summary["shifted_forecasts"] == evaluate.shift_summary(
        shifts, rows["rules"]["tuned"], rows["trend_only"]["tuned"],
        since={"published": rows["rules"]["since_freeze"]["total_return"],
               "trend_only": rows["trend_only"]["since_freeze"]["total_return"]})
    assert summary["shifted_forecasts"]["shifts"] == len(probs) - 59

    trips = evaluate.round_trips(curve, positions)
    assert tables["trades"].equals(trips)
    assert summary["trades"] == evaluate.trade_summary(trips, curve, FREEZE)
    the_filter = regime.run_rules(test, probs, use_model=False)[1]
    assert summary["since_freeze_against_the_filter"] == evaluate.against_the_filter(
        test, probs, positions, the_filter, f)
    assert summary["since_freeze_against_the_filter"]["days_held_differently"] > 0
    assert len(summary["since_freeze_against_the_filter"]["switches"]) \
        == rows["rules"]["since_freeze"]["trades"]


def test_evaluate_probabilities_health_and_nudging(evaluated, market, data, walk, ran):
    summary, tables, _, _ = evaluated
    btc, vix = market
    test, probs, _ = walk
    _, positions = ran
    result = summary["probabilities"]
    assert result["percentile_5"] == np.percentile(probs, 5)
    assert result["median"] == np.median(probs)
    assert result["percentile_95"] == np.percentile(probs, 95)
    assert result["share_above_buy"] == (probs > 0.51).mean()
    assert result["share_below_sell"] == (probs < 0.46).mean()
    assert result["share_above_buy"] + result["share_between"] + result["share_below_sell"] \
        == pytest.approx(1.0)
    others = np.array([regime.walk_forward(data, seed=seed)[1] for seed in (0, 1)])
    assert result["median_change_with_another_seed"] == pytest.approx(np.median(np.abs(others - probs)))
    assert result["percentile_90_change_with_another_seed"] == pytest.approx(
        np.percentile(np.abs(others - probs), 90))
    assert 0 < result["median_change_with_another_seed"] < 0.05

    assert summary["health_check"]["latest"] == regime.health_check(data)
    cut = pd.Timestamp(FREEZE)
    assert summary["health_check"]["as_published"] == regime.health_check(
        regime.prepare(btc[btc.index <= cut], vix[vix.index <= cut]))
    assert summary["health_check"]["as_published"]["last_day"] == FREEZE

    # one nudge of each size, smallest first, each the run nudged_run gives for draw 0
    assert summary["nudged_prices"] == evaluate.nudge_summary(
        [evaluate.nudged_run(btc, vix, FREEZE, scale, 0, probs, positions) for scale in evaluate.NUDGES],
        summary["rows"]["rules"]["tuned"]["total_return"])
    assert [entry["relative_size"] for entry in summary["nudged_prices"]] == [1e-10, 1e-5, 1e-4]
    assert [entry["runs"] for entry in summary["nudged_prices"]] == [1, 1, 1]
    # the tiniest nudge changes no position, so it is neither ahead of nor behind the published run
    tiniest = summary["nudged_prices"][0]
    assert tiniest["largest_probability_change"] == 0.0
    assert tiniest["runs_with_a_different_position"] == 0
    assert tiniest["of_those_ahead_of_published"] == tiniest["of_those_behind_published"] == 0


def test_the_summary_is_plain_json_without_missing_numbers(evaluated):
    summary = evaluated[0]
    text = json.dumps(summary, allow_nan=False)
    assert json.loads(text)["rows"]["rules"]["tuned"]["trades"] == summary["rows"]["rules"]["tuned"]["trades"]


def test_evaluate_with_the_model_refitted_daily(market, monkeypatch):
    btc, vix = market
    cut = pd.Timestamp("2021-04-30")
    btc, vix = btc[btc.index <= cut], vix[vix.index <= cut]
    data = regime.prepare(btc, vix)
    test, probs, refits = regime.walk_forward(data, interval=1)
    assert len(refits) == len(test) == 120
    expected = evaluate.two_windows(*regime.run_rules(test, probs), "2021-03-15")
    assert evaluate.refitted_daily(data, "2021-03-15") == expected

    summary, tables, curves = evaluate.evaluate(
        btc, vix, seeds=[42], phases=[0], pairs=[], nudge_runs=0, daily=True,
        freeze="2021-03-15", jobs=1, log=lambda line: None)
    assert summary["rows"]["rules_refitted_daily"] == expected

    # nudged runs are compared with the return on the tuned days, not with any other figure
    seen = []
    real = evaluate.nudge_summary
    monkeypatch.setattr(evaluate, "nudge_summary",
                        lambda rows, published: seen.append((len(rows), published)) or real(rows, published))
    nudged, _, _ = evaluate.evaluate(
        btc, vix, seeds=[42], phases=[0], pairs=[], nudge_runs=1, daily=False,
        freeze="2021-03-15", jobs=1, log=lambda line: None)
    assert seen == [(3, nudged["rows"]["rules"]["tuned"]["total_return"])]
    assert nudged["rows"]["rules"]["tuned"]["total_return"] \
        != nudged["rows"]["rules"]["since_freeze"]["total_return"]
    assert len(nudged["nudged_prices"]) == 3
    assert summary["rows"]["rules_refitted_daily"] != summary["rows"]["rules"]
    assert list(tables["seeds"]["seed"]) == [42] and list(tables["phases"]["phase"]) == [0]
    assert tables["seeds"].total_return[0] == summary["rows"]["rules"]["tuned"]["total_return"]
    # no other seed, no pair and no nudged run was asked for
    assert summary["probabilities"]["median_change_with_another_seed"] is None
    assert summary["seeds"]["days_position_differs"] is None
    assert summary["random_pairs"] is None and len(tables["random_pairs"]) == 0
    assert summary["nudged_prices"] == []
    json.dumps(summary, allow_nan=False)


# ------------------------------------------------------------------ the charts
def day_of(value):
    """A point on a chart's time axis as a date, whichever way matplotlib kept it."""
    if isinstance(value, (int, float, np.floating)):
        return matplotlib.dates.num2date(value).date()
    return pd.Timestamp(value).date()


def test_the_equity_chart_draws_what_its_labels_say(evaluated):
    summary, tables, curves, _ = evaluated
    figure = evaluate.equity_figure(curves, summary["data"]["freeze_date"])
    left, right = figure.axes
    assert (left.get_title(), right.get_title()) == evaluate.EQUITY_TITLES
    assert "never tuned" not in left.get_title()
    for axis, window, pairs in ((left, "earlier", "pairs_earlier"), (right, "tuned", "pairs_tuned")):
        lines = {line.get_label(): line for line in axis.get_lines()}
        for key, label in (("rules", "the rules as published"),
                           ("trend_only", "200-day trend filter alone"),
                           ("buy_and_hold", "BTC, bought and held")):
            curve = curves[window][key]
            assert np.allclose(lines[label].get_ydata(), (curve / curve.iloc[0]).values), (window, key)
            assert day_of(lines[label].get_xdata()[0]) == curve.index[0].date()
            assert day_of(lines[label].get_xdata()[-1]) == curve.index[-1].date()
        grey = [line for line in axis.get_lines() if line.get_color() == "#b8b8b8"]
        assert len(grey) == len(curves[pairs]) == 4
        for line, curve in zip(grey, curves[pairs]):
            assert np.allclose(line.get_ydata(), (curve / curve.iloc[0]).values)
        assert axis.get_yscale() == "log"
    # the three named lines really are three different things
    assert curves["tuned"]["rules"].iloc[-1] != curves["tuned"]["trend_only"].iloc[-1]
    dashed = [line for line in right.get_lines() if line.get_linestyle() == "--"]
    assert len(dashed) == 1 and day_of(dashed[0].get_xdata()[0]) == pd.Timestamp(FREEZE).date()
    assert not [line for line in left.get_lines() if line.get_linestyle() == "--"]
    assert [text.get_text() for text in figure.legends[0].get_texts()] == [
        "the rules, random seed and start day", "the rules as published",
        "200-day trend filter alone", "BTC, bought and held"]
    plt.close(figure)


def test_the_threshold_chart_puts_each_pair_in_its_place(evaluated):
    summary, tables, _, _ = evaluated
    grid = tables["thresholds"]
    figure = evaluate.thresholds_figure(grid)
    axis = figure.axes[0]
    shown = np.ma.filled(axis.images[0].get_array().astype(float), np.nan)
    assert shown.shape == (10, 10)
    assert [label.get_text() for label in axis.get_xticklabels()] == [f"{v:.2f}" for v in evaluate.SELL_GRID]
    assert [label.get_text() for label in axis.get_yticklabels()] == [f"{v:.2f}" for v in evaluate.BUY_GRID]
    assert "sell" in axis.get_xlabel() and "buy" in axis.get_ylabel()
    for buy, sell in ((0.51, 0.46), (0.55, 0.43), (0.47, 0.42), (0.56, 0.51)):
        value = grid[(grid.buy_above == buy) & (grid.sell_below == sell)].total_return.iloc[0]
        row, column = evaluate.BUY_GRID.index(buy), evaluate.SELL_GRID.index(sell)
        assert shown[row, column] == pytest.approx(100 * value)
    assert np.isnan(shown[0, 9])                    # buy 0.47 with sell 0.51 is not a pair
    assert np.isnan(shown).sum() == 15
    bold = [text for text in axis.texts if text.get_fontweight() == "bold"]
    assert len(bold) == 1 and bold[0].get_position() == (4, 4)       # sell 0.46 across, buy 0.51 up
    assert bold[0].get_text() == f"{100 * summary['rows']['rules']['tuned']['total_return']:.0f}"
    assert len(axis.texts) == 85
    plt.close(figure)


# ----------------------------------------------------------------- the script
def test_a_quick_run_does_not_write_into_the_tracked_results():
    assert evaluate.output_folder(None, quick=False) == "results"
    assert evaluate.output_folder(None, quick=True) == "results_quick"
    assert evaluate.output_folder("elsewhere", quick=True) == "elsewhere"
    assert evaluate.output_folder("elsewhere", quick=False) == "elsewhere"


def test_the_full_run_uses_a_hundred_seeds_sixty_start_days_and_two_hundred_pairs():
    full, quick = evaluate.SETTINGS["full"], evaluate.SETTINGS["quick"]
    assert list(full["seeds"]) == list(range(100)) and list(full["phases"]) == list(range(60))
    assert full["pairs"] == 200 and full["nudge_runs"] == 10 and full["daily"] is True
    assert 42 in quick["seeds"] and quick["daily"] is False and quick["pairs"] < 20


def test_the_versions_recorded_are_the_ones_running():
    assert evaluate.made_with() == {"python": platform.python_version(),
                                    "scikit-learn": sklearn.__version__,
                                    "numpy": np.__version__, "pandas": pd.__version__}


def test_main_writes_the_results_and_the_price_checksums(market, tmp_path, monkeypatch, capsys):
    btc, vix = market
    monkeypatch.setattr(regime, "download",
                        lambda ticker, attempts=3: (btc if ticker == "BTC-USD" else vix).copy())
    monkeypatch.setitem(evaluate.SETTINGS, "quick", dict(seeds=[0, 42], phases=[0], pairs=3,
                                                         nudge_runs=1, daily=False))
    defaults = list(evaluate.evaluate.__defaults__)
    defaults[-3], defaults[-1] = FREEZE, lambda line: None           # freeze=..., log=...
    monkeypatch.setattr(evaluate.evaluate, "__defaults__", tuple(defaults))
    out, cache = tmp_path / "out", tmp_path / "cache"
    # the made-up prices run to the end of 2023; --end must cut them at the day asked for
    evaluate.main(["--quick", "--end", "2023-06-30", "--jobs", "1", "--out", str(out),
                   "--cache", str(cache)])

    assert sorted(p.name for p in out.iterdir()) == [
        "equity.png", "phases.csv", "random_pairs.csv", "seeds.csv", "summary.json",
        "thresholds.csv", "thresholds.png", "trades.csv"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["data"]["last_day"] == "2023-06-30" and summary["data"]["freeze_date"] == FREEZE
    assert sorted(p.name for p in cache.iterdir()) == ["BTC_to_2023-06-30.csv", "VIX_to_2023-06-30.csv"]
    for name in ("BTC", "VIX"):
        assert summary["prices"][name]["file"] == f"{name}_to_2023-06-30.csv"
        content = (cache / f"{name}_to_2023-06-30.csv").read_bytes()
        assert summary["prices"][name]["md5"] == hashlib.md5(content).hexdigest()
    assert summary["made_with"] == evaluate.made_with()

    seeds = pd.read_csv(out / "seeds.csv")
    assert list(seeds["seed"]) == [0, 42]
    assert seeds.total_return[1] == pytest.approx(summary["rows"]["rules"]["tuned"]["total_return"],
                                                  abs=5e-7)
    assert (seeds.round(6) == seeds).all().all()                 # written to six decimals
    pairs = pd.read_csv(out / "random_pairs.csv")
    assert list(zip(pairs["seed"], pairs["phase"])) == evaluate.random_pairs(3)
    trades = pd.read_csv(out / "trades.csv", parse_dates=["entry", "exit"])
    assert len(trades) >= summary["trades"]["count"]
    assert (out / "equity.png").stat().st_size > 20_000
    assert (out / "thresholds.png").stat().st_size > 20_000
    assert "wrote" in capsys.readouterr().out
