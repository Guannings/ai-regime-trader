"""
How much of the headline result comes from the rules, and how much from
choices that should not matter?

The backtest's rules in DL.01.3.7.2.1.py have not changed since 19 March
2026, when their features, thresholds and model settings were tuned on a
backtest that starts in January 2021. This script reruns them without the
dashboard on three stretches of days:

  earlier       2018 to 2020. No backtest in this repository ever covered
                these years, so no trading result from them was seen while
                the rules were tuned. (The dashboard's accuracy check did use
                them, and the tuning looked at that check.) The same is done
                from 2017, because where this stretch starts turns out to
                decide what it shows.
  tuned         1 January 2021 to 18 March 2026, the days the rules were
                tuned on. The published headline comes from here.
  since freeze  19 March 2026 on. The rules have not changed since.

and reports:

  * the published run next to buy-and-hold, the 200-day trend filter alone,
    the model alone and cash;
  * what happens when a choice that should not matter is changed: the
    model's random seed, the day the 60-day refitting cycle starts, both at
    once, the two thresholds, and the prices by a tiny amount;
  * whether the model can forecast at all, and what the rules earn when its
    forecasts are moved to the wrong days.

Usage:
    python evaluate.py                    # prices to yesterday; about 4 minutes on 8 cores
    python evaluate.py --end 2026-12-25   # prices up to and including that day
    python evaluate.py --jobs 1           # one process: about 30 minutes
    python evaluate.py --quick            # a handful of reruns: under a minute

Prices are downloaded from Yahoo Finance once and kept in data_cache/ (not
tracked). Results go to results/ (tracked): summary.json, seeds.csv,
phases.csv, random_pairs.csv, thresholds.csv, trades.csv, equity.png,
thresholds.png. A --quick run goes to results_quick/ (not tracked) unless
--out says otherwise.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import regime  # noqa: E402

PUBLISHED_SEED = regime.MODEL_PARAMS["random_state"]
EARLIER_START = "2018-01-01"    # the earlier window: from here to the day before the tuned backtest
LONGER_START = "2017-01-01"     # the same window started a year sooner
BUY_GRID = [round(0.47 + 0.01 * k, 2) for k in range(10)]      # 0.47 ... 0.56
SELL_GRID = [round(0.42 + 0.01 * k, 2) for k in range(10)]     # 0.42 ... 0.51
SMALLEST_SHIFT = 30             # days; shorter shifts would still overlap the real forecasts
NUDGES = (1e-10, 1e-5, 1e-4)    # relative sizes of the price changes tried
MEASURES = ("total_return", "sharpe", "max_drawdown")


# --------------------------------------------------------------------- windows
def freeze_position(index, freeze):
    """Position in `index` of the last day up to and including the freeze date."""
    return int(index.searchsorted(pd.Timestamp(freeze), side="right")) - 1


def whole_window(curve, positions):
    """Measures over a whole run. positions[k] is what was held from day k to day k + 1."""
    return {**regime.measures(curve), "days_in_btc": float(np.mean(positions[:-1])),
            "trades": regime.trades(positions[:-1])}


def two_windows(curve, positions, freeze):
    """
    Measures on the days the rules were tuned on (up to the close of the
    freeze date) and on the days since (from that close on).

    positions[k] is what was held from the close of day k to the close of day
    k + 1, so the tuned window uses the positions decided before the freeze
    date and the other window those decided from it on.
    """
    f = freeze_position(curve.index, freeze)
    if f < 2 or len(curve) - 1 - f < 2:
        raise ValueError("the freeze date must lie inside the test window, "
                         "with at least two days on each side")
    return {"tuned": {**regime.measures(curve.iloc[:f + 1]),
                      "days_in_btc": float(np.mean(positions[:f])),
                      "trades": regime.trades(positions[:f])},
            "since_freeze": {**regime.measures(curve.iloc[f:]),
                             "days_in_btc": float(np.mean(positions[f:-1])),
                             "trades": regime.trades(positions[f:-1], positions[f - 1])}}


def earlier_days(data):
    """The rows before the tuned backtest starts."""
    return data[data.index < regime.TEST_START]


def carried_back_phase(days, interval=regime.RETRAIN_INTERVAL):
    """
    The start day that puts the earlier window's refits on the published
    calendar. The published backtest refits on its first day, 1 January 2021,
    and every 60 days after. Counting 60 days at a time backwards from there
    lands on day `days % interval` of a window of `days` days that ends the
    day before: 17 January 2018 for 2018 to 2020.
    """
    return days % interval


def published_on_earlier_days(early, start):
    """
    The published seed on the days from `start` to the end of 2020. Returns
    (test rows, probabilities, refits, start day, runs): the refit calendar of
    the published backtest is carried back, and the run with the cycle
    restarted on `start` instead is added to the runs.
    """
    restarted_test, restarted_probs, _ = regime.walk_forward(early, test_start=start)
    carried = carried_back_phase(len(restarted_test))
    test, probs, refits = regime.walk_forward(early, test_start=start, phase=carried)
    runs = simple_rules(test, probs)
    runs["rules_cycle_restarted"] = regime.run_rules(restarted_test, restarted_probs)
    return test, probs, refits, carried, runs


def days_before(index, day):
    """How many days of a run fall before `day`: 365 for a run that starts on 1 January 2017 and `day` a year later."""
    return int((index < pd.Timestamp(day)).sum())


def first_days(test, probs, curve, positions, days):
    """
    What a run did in its first `days` days: on how many of them it held BTC
    (the position decided on day k is held on day k + 1), the highest
    probability the model gave on any of them, and the return next to buying
    and holding.
    """
    return {"days": int(days),
            "days_in_btc": int(positions[:days - 1].sum()),
            "highest_probability": float(probs[:days].max()),
            "rules": float(curve.iloc[days - 1] / curve.iloc[0] - 1),
            "buy_and_hold": float(test['BTC'].iloc[days - 1] / test['BTC'].iloc[0] - 1)}


def simple_rules(test, probs):
    """(curve, positions) of the rules and of the simple alternatives, on one window."""
    return {"rules": regime.run_rules(test, probs),
            "buy_and_hold": (regime.buy_and_hold(test), np.ones(len(test), dtype=int)),
            "trend_only": regime.run_rules(test, probs, use_model=False),
            "model_only": regime.run_rules(test, probs, use_trend=False),
            "cash": regime.run_rules(test, np.zeros(len(test)), use_trend=False),
            "rules_if_cash_earned_nothing": regime.run_rules(test, probs, cash_rate=0.0),
            "trend_only_if_cash_earned_nothing":
                regime.run_rules(test, probs, use_model=False, cash_rate=0.0)}


# ------------------------------------------------------------ small summaries
def spread(values):
    """Lowest, middle and highest of the values that exist; None when there are none."""
    values = pd.Series(values, dtype=float).dropna()
    if values.empty:
        return None
    return {"min": float(values.min()), "median": float(values.median()), "max": float(values.max())}


def versus(values, benchmark):
    """How many of `values` are above, level with (to twelve decimals) and below a benchmark."""
    values = np.asarray(values, dtype=float)
    level = np.isclose(values, benchmark, rtol=0, atol=1e-12)
    return {"above": int(((values > benchmark) & ~level).sum()), "level": int(level.sum()),
            "below": int(((values < benchmark) & ~level).sum())}


def rank_link(first, second):
    """
    Spearman's rank correlation between two columns of reruns: +1 when the
    runs that did best on one also did best on the other, 0 when one says
    nothing about the other.

    Rounded to nine decimals first. Many runs end level with one another
    (they held the same positions), and without rounding their order would be
    decided by the last bit of a float.
    """
    first = pd.Series(np.asarray(first, dtype=float)).round(9)
    second = pd.Series(np.asarray(second, dtype=float)).round(9)
    return float(first.corr(second, method="spearman"))


def describe(values, **benchmarks):
    """
    The spread of a column of reruns and how it compares with named
    benchmarks: describe(returns, published=2.15, trend_only=1.45) adds
    "versus_published" and "versus_trend_only", and records the two values
    under "benchmarks". For every column used here a larger number is the
    better one (a drawdown of -0.2 is above one of -0.5).
    """
    result = spread(values)
    if result is None or not benchmarks:
        return result
    result["benchmarks"] = {name: float(benchmark) for name, benchmark in benchmarks.items()}
    for name, benchmark in benchmarks.items():
        result[f"versus_{name}"] = versus(values, benchmark)
    return result


# ------------------------------------------------------- can the model forecast?
def auc(outcome, said):
    """
    The chance that a day BTC rose got a higher probability than a day it
    fell: 0.5 is a coin, 1 is perfect. None when every day went the same way,
    because there is then nothing to rank.
    """
    if outcome.min() == outcome.max():
        return None
    return float(roc_auc_score(outcome, said))


def forecast_skill(test, probs, first, after):
    """
    How well the probabilities of test days first .. after - 1 called what
    BTC did over the next ten days (days without an outcome are left out).

    `accuracy` reads a probability above 0.5 as "up". `balanced_accuracy`
    gives up days and down days equal weight (the share of up days called up
    and the share of down days called down, averaged), so that always giving
    one answer scores 0.5 whichever way the market went. `up_share` is what
    always answering "up" would have scored. `auc` is explained above.
    """
    rows = np.arange(len(test))
    keep = test['Target'].notna().values & (rows >= first) & (rows < after)
    outcome = test['Target'].values[keep].astype(int)
    said = probs[keep]
    called_up = said > 0.5
    rose, fell = outcome == 1, outcome == 0
    balanced = None
    if rose.any() and fell.any():
        balanced = float((called_up[rose].mean() + (~called_up)[fell].mean()) / 2)
    return {"days": int(keep.sum()), "up_share": float(outcome.mean()),
            "said_up_share": float(called_up.mean()),
            "accuracy": float((called_up == rose).mean()),
            "balanced_accuracy": balanced,
            "auc": auc(outcome, said)}


def shifted_auc(test, probs, first, after, smallest=SMALLEST_SHIFT):
    """
    The same score with the forecasts moved to the wrong days: every shift of
    at least `smallest` days, wrapping round inside the window. This shows the
    range a forecast with no information reaches on these outcomes.
    """
    rows = np.arange(len(test))
    keep = test['Target'].notna().values & (rows >= first) & (rows < after)
    outcome = test['Target'].values[keep].astype(int)
    said = probs[keep]
    real = auc(outcome, said)
    shifts = range(smallest, len(said) - smallest + 1)
    if real is None or len(shifts) == 0:
        return None
    scores = np.array([roc_auc_score(outcome, np.roll(said, k)) for k in shifts])
    return {"shifts": int(len(scores)), "low": float(np.percentile(scores, 2.5)),
            "median": float(np.median(scores)), "high": float(np.percentile(scores, 97.5)),
            "at_least_as_good": int((scores >= real).sum())}


def shifted_forecasts(test, probs, measure, smallest=SMALLEST_SHIFT):
    """
    The rules run on the same forecasts moved k days later (wrapping round),
    for every k from `smallest` up. A shifted copy has the same values and the
    same day-to-day persistence as the real forecasts, and the trend filter
    and thresholds are untouched, but the forecasts no longer belong to their
    days. measure(curve, positions) gives the numbers kept; one row per shift.
    """
    rows = []
    for k in range(smallest, len(probs) - smallest + 1):
        curve, positions = regime.run_rules(test, np.roll(probs, k))
        rows.append({"shift": k, **measure(curve, positions)})
    return pd.DataFrame(rows)


def own_copies(test, probs):
    """
    A run against shifted copies of its own forecasts: the share of the
    copies that did at least as well as the run on each measure, and the
    share of days the copies held BTC (the middle copy).
    """
    mine = whole(*regime.run_rules(test, probs))
    copies = shifted_forecasts(test, probs, whole)
    return {**{key: float((copies[key] >= mine[key]).mean()) for key in MEASURES},
            "days_in_btc": float(copies.days_in_btc.median())}


def tuned_and_since(freeze):
    """The numbers kept for each rerun of the tuned backtest."""
    def measure(curve, positions):
        result = two_windows(curve, positions, freeze)
        tuned = result["tuned"]
        return {"total_return": tuned["total_return"], "sharpe": tuned["sharpe"],
                "max_drawdown": tuned["max_drawdown"], "trades": tuned["trades"],
                "days_in_btc": tuned["days_in_btc"],
                "since_freeze": result["since_freeze"]["total_return"]}
    return measure


def whole(curve, positions):
    """The numbers kept for each rerun of the earlier window."""
    result = whole_window(curve, positions)
    return {key: result[key] for key in ("total_return", "sharpe", "max_drawdown", "trades",
                                         "days_in_btc")}


# ------------------------------------------------------------------- trades
def round_trips(curve, positions):
    """
    Every stay in BTC: the close it was bought at, the close it was sold at,
    days held and the return (the entry cost is in, the exit cost is not; a
    stay still open at the end is closed on the last day).
    """
    held = positions[:-1]
    rows, start = [], None
    for k, position in enumerate(held):
        if position == 1 and start is None:
            start = k
        elif position == 0 and start is not None:
            rows.append((start, k))
            start = None
    if start is not None:
        rows.append((start, len(held)))
    return pd.DataFrame([{"entry": curve.index[a], "exit": curve.index[b], "days": b - a,
                          "return": float(curve.iloc[b] / curve.iloc[a] - 1)} for a, b in rows],
                        columns=["entry", "exit", "days", "return"])


def trade_summary(trips, curve, freeze):
    """The stays that ended by the freeze date, and how much of the growth the best ones carry."""
    f = freeze_position(curve.index, freeze)
    done = trips[trips["exit"] <= curve.index[f]].sort_values("return", ascending=False)
    growth = np.log1p(done["return"])
    whole_growth = float(np.log(curve.iloc[f] / curve.iloc[0]))
    best = done.iloc[0]
    return {"count": int(len(done)), "winners": int((done["return"] > 0).sum()),
            "median_days": float(done["days"].median()),
            "best": {"entry": best["entry"].strftime("%Y-%m-%d"),
                     "exit": best["exit"].strftime("%Y-%m-%d"), "return": float(best["return"])},
            "best_three_returns": [float(r) for r in done["return"].head(3)],
            "best_share_of_growth": float(growth.iloc[0] / whole_growth),
            "best_three_share_of_growth": float(growth.head(3).sum() / whole_growth),
            "all_but_best_three_return": float(np.expm1(growth.iloc[3:].sum()))}


def against_the_filter(test, probs, positions, filter_positions, f):
    """
    Since the freeze: every switch the rules made, and the days on which they
    held something different from the 200-day filter alone.
    """
    price, average = test['BTC'].values, test['SMA_200'].values
    switches = []
    for k in range(f, len(test) - 1):
        if positions[k] != positions[k - 1]:
            switches.append({"day": test.index[k].strftime("%Y-%m-%d"),
                             "to": "BTC" if positions[k] == 1 else "cash",
                             "probability": float(probs[k]),
                             "above_average": bool(price[k] > average[k])})
    days = np.arange(f, len(test) - 1)
    differ = days[positions[f:-1] != filter_positions[f:-1]]
    result = {"switches": switches, "days_held_differently": int(len(differ)),
              "stretches": int((np.diff(differ) > 1).sum() + 1) if len(differ) else 0}
    if len(differ):
        first, last = int(differ[0]), int(differ[-1])
        result.update({"first_day": test.index[first].strftime("%Y-%m-%d"),
                       "last_day": test.index[last].strftime("%Y-%m-%d"),
                       "held_by_the_rules": "BTC" if positions[first] == 1 else "cash",
                       "btc_return_from_first_to_last": float(price[last + 1] / price[first] - 1)})
    return result


# ---------------------------------------------- reruns with one thing changed
def rerun(data, freeze, published_positions, seed, phase, earlier_phase=None, keep=False,
          copies=False):
    """
    The rules with another random seed and another start day of the refitting
    cycle. Returns the row for the tables and, when keep is set, the curve(s)
    and the probabilities.

    With `earlier_phase` given, the 2018-2020 window is run as well, with its
    own refitting cycle started on that day of the window. With `copies`, that
    run is also set against shifted copies of its own forecasts, and the same
    is done for the window started in 2017. That window's cycle starts on the
    same day number counted from 1 January 2017, so its refit days are not
    those of the 2018 window; it is a rerun of its own, not the 2018 one
    extended.
    """
    test, probs, _ = regime.walk_forward(data, seed=seed, phase=phase)
    curve, positions = regime.run_rules(test, probs)
    f = freeze_position(curve.index, freeze)
    no_cash, no_cash_positions = regime.run_rules(test, probs, cash_rate=0.0)
    row = {"seed": seed, "phase": phase, **tuned_and_since(freeze)(curve, positions),
           "total_return_no_cash":
               two_windows(no_cash, no_cash_positions, freeze)["tuned"]["total_return"],
           "auc_tuned": forecast_skill(test, probs, 0, f)["auc"],
           "auc_since": forecast_skill(test, probs, f, len(test))["auc"],
           "days_position_differs": float(np.mean(positions[:-1] != published_positions[:-1]))}
    kept = {"curve": curve, "probs": probs} if keep else {}
    if earlier_phase is not None:
        early_test, early_probs, _ = regime.walk_forward(
            earlier_days(data), test_start=EARLIER_START, seed=seed, phase=earlier_phase)
        early_curve, early_positions = regime.run_rules(early_test, early_probs)
        row.update({f"earlier_{key}": value
                    for key, value in whole(early_curve, early_positions).items()})
        row["earlier_total_return_no_cash"] = regime.measures(
            regime.run_rules(early_test, early_probs, cash_rate=0.0)[0])["total_return"]
        row["earlier_auc"] = forecast_skill(early_test, early_probs, 0, len(early_test))["auc"]
        if keep:
            kept["earlier_curve"] = early_curve
        if copies:
            row.update({f"earlier_copies_{key}": value
                        for key, value in own_copies(early_test, early_probs).items()})
            long_test, long_probs, _ = regime.walk_forward(
                earlier_days(data), test_start=LONGER_START, seed=seed, phase=earlier_phase)
            long_curve, long_positions = regime.run_rules(long_test, long_probs)
            row.update({f"longer_{key}": value
                        for key, value in whole(long_curve, long_positions).items()})
            start = first_days(long_test, long_probs, long_curve, long_positions,
                               days_before(long_test.index, EARLIER_START))
            row["longer_first_year_days_in_btc"] = start["days_in_btc"]
            row["longer_first_year_highest_probability"] = start["highest_probability"]
            row["longer_auc"] = forecast_skill(long_test, long_probs, 0, len(long_test))["auc"]
            row.update({f"longer_copies_{key}": value
                        for key, value in own_copies(long_test, long_probs).items()})
    return row, kept


def refitted_daily(data, freeze):
    """The rules with the model refitted every day, which is what the dashboard's live signal does."""
    test, probs, _ = regime.walk_forward(data, interval=1)
    return two_windows(*regime.run_rules(test, probs), freeze)


def nudged(frame, rng, scale):
    """The same prices with every close multiplied by 1 + scale x (a standard normal draw)."""
    copy = frame.copy()
    copy["Close"] = copy["Close"] * (1 + scale * rng.standard_normal(len(copy)))
    return copy


def nudged_run(btc, vix, freeze, scale, draw, published_probs, published_positions):
    """The published run on prices changed by about one part in 1 / scale."""
    rng = np.random.default_rng([draw, int(round(-np.log10(scale)))])
    data = regime.prepare(nudged(btc, rng, scale), vix)
    test, probs, _ = regime.walk_forward(data)
    curve, positions = regime.run_rules(test, probs)
    return {"scale": scale, "draw": draw,
            "total_return": two_windows(curve, positions, freeze)["tuned"]["total_return"],
            "largest_probability_change": float(np.abs(probs - published_probs).max()),
            "days_with_a_different_position": int((positions != published_positions).sum())}


def nudge_summary(rows, published):
    """
    One entry per size of nudge, smallest first; `published` is the return on
    the real prices. A nudge that changes no position still moves the money a
    little, and that is not a different result: the runs ahead of and behind
    the published one are counted among those that changed a position.
    """
    result = []
    for scale in sorted({row["scale"] for row in rows}):
        group = pd.DataFrame([row for row in rows if row["scale"] == scale])
        changed = group[group.days_with_a_different_position > 0]
        result.append({"relative_size": float(scale), "runs": int(len(group)),
                       "total_return": spread(group.total_return),
                       "largest_probability_change": float(group.largest_probability_change.max()),
                       "runs_with_a_different_position": int(len(changed)),
                       "of_those_ahead_of_published": int((changed.total_return > published).sum()),
                       "of_those_behind_published": int((changed.total_return < published).sum())})
    return result


def run_many(tasks, jobs):
    """
    function(*args) for each (function, args) in `tasks`, results in the same
    order; in `jobs` processes when jobs > 1. Every task carries its own fixed
    seed, so the numbers do not depend on `jobs`.
    """
    if jobs <= 1 or len(tasks) <= 1:
        return [function(*args) for function, args in tasks]
    # "spawn" starts each worker clean; forking a process that already runs threads can hang
    with ProcessPoolExecutor(max_workers=jobs,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(function, *args) for function, args in tasks]
        return [future.result() for future in futures]


def random_pairs(count, seeds=100, phases=regime.RETRAIN_INTERVAL):
    """`count` different (seed, phase) pairs, drawn the same way every time."""
    rng = np.random.default_rng(2026)
    drawn = rng.choice(seeds * phases, size=count, replace=False)
    return [(int(k // phases), int(k % phases)) for k in drawn]


def threshold_grid(test, probs, freeze):
    measure = tuned_and_since(freeze)
    rows = []
    for buy in BUY_GRID:
        for sell in SELL_GRID:
            if sell >= buy:
                continue
            row = measure(*regime.run_rules(test, probs, buy_above=buy, sell_below=sell))
            rows.append({"buy_above": buy, "sell_below": sell, **row})
    return pd.DataFrame(rows).drop(columns=["trades", "days_in_btc"])


def threshold_summary(grid, trend_only_total_return):
    """Where the published pair sits in the grid, and among the eight pairs one step away."""
    is_published = (grid.buy_above == regime.BUY_ABOVE) & (grid.sell_below == regime.SELL_BELOW)
    here = grid[is_published].iloc[0]
    near = grid[((grid.buy_above - regime.BUY_ABOVE).abs() < 0.015)
                & ((grid.sell_below - regime.SELL_BELOW).abs() < 0.015) & ~is_published]
    return {"count": int(len(grid)),
            "total_return": describe(grid.total_return, published=here.total_return,
                                     trend_only=trend_only_total_return),
            "sharpe": describe(grid.sharpe, published=here.sharpe),
            "neighbours": int(len(near)),
            "neighbours_total_return": describe(near.total_return, published=here.total_return),
            "neighbours_sharpe": describe(near.sharpe, published=here.sharpe)}


# ----------------------------------------------------------- table summaries
def table_summary(table, rows):
    """A table of reruns of the tuned backtest against the published run and the simple rules."""
    tuned, since = rows["rules"]["tuned"], rows["rules"]["since_freeze"]
    trend, hold = rows["trend_only"], rows["buy_and_hold"]
    return {
        "count": int(len(table)),
        "total_return": describe(table.total_return, published=tuned["total_return"],
                                 trend_only=trend["tuned"]["total_return"],
                                 buy_and_hold=hold["tuned"]["total_return"]),
        "sharpe": describe(table.sharpe, published=tuned["sharpe"],
                           trend_only=trend["tuned"]["sharpe"],
                           buy_and_hold=hold["tuned"]["sharpe"]),
        "max_drawdown": describe(table.max_drawdown, published=tuned["max_drawdown"],
                                 trend_only=trend["tuned"]["max_drawdown"]),
        "days_in_btc": spread(table.days_in_btc),
        "since_freeze": describe(table.since_freeze, published=since["total_return"],
                                 trend_only=trend["since_freeze"]["total_return"]),
        "total_return_no_cash": describe(
            table.total_return_no_cash,
            published=rows["rules_if_cash_earned_nothing"]["tuned"]["total_return"],
            trend_only=rows["trend_only_if_cash_earned_nothing"]["tuned"]["total_return"],
            buy_and_hold=hold["tuned"]["total_return"]),
    }


def earlier_summary(table, rows):
    """The earlier-window columns of a table of reruns against that window's simple rules."""
    rules, trend, hold = rows["rules"], rows["trend_only"], rows["buy_and_hold"]
    return {
        "count": int(len(table)),
        "total_return": describe(table.earlier_total_return, published=rules["total_return"],
                                 trend_only=trend["total_return"],
                                 buy_and_hold=hold["total_return"]),
        "sharpe": describe(table.earlier_sharpe, published=rules["sharpe"],
                           trend_only=trend["sharpe"], buy_and_hold=hold["sharpe"]),
        "max_drawdown": describe(table.earlier_max_drawdown, published=rules["max_drawdown"],
                                 trend_only=trend["max_drawdown"]),
        "days_in_btc": spread(table.earlier_days_in_btc),
        "total_return_no_cash": describe(
            table.earlier_total_return_no_cash,
            published=rows["rules_if_cash_earned_nothing"]["total_return"],
            trend_only=rows["trend_only_if_cash_earned_nothing"]["total_return"],
            buy_and_hold=hold["total_return"]),
    }


def shift_summary(shifts, published, trend_only, since=None):
    """
    The shifted copies of the published run's forecasts on one window, against
    that run and against the trend filter alone. `since` adds the days since
    the freeze.
    """
    result = {"shifts": int(len(shifts))}
    for key in MEASURES:
        result[key] = describe(shifts[key], published=published[key], trend_only=trend_only[key])
    result["days_in_btc"] = spread(shifts.days_in_btc)
    if since is not None:
        result["since_freeze"] = describe(shifts.since_freeze, **since)
    return result


def copies_summary(table, prefix):
    """
    Each rerun against copies of its own forecasts: over the reruns, the
    spread of the share of copies that did at least as well, measure by
    measure, and of the share of days the copies held BTC.
    """
    return {key: spread(table[f"{prefix}_copies_{key}"]) for key in (*MEASURES, "days_in_btc")}


def longer_summary(table, rows):
    """The columns of the window started in 2017 against that window's simple rules."""
    rules, trend, hold = rows["rules"], rows["trend_only"], rows["buy_and_hold"]
    return {
        "count": int(len(table)),
        "total_return": describe(table.longer_total_return, published=rules["total_return"],
                                 trend_only=trend["total_return"],
                                 buy_and_hold=hold["total_return"]),
        "sharpe": describe(table.longer_sharpe, published=rules["sharpe"],
                           trend_only=trend["sharpe"], buy_and_hold=hold["sharpe"]),
        "max_drawdown": describe(table.longer_max_drawdown, published=rules["max_drawdown"],
                                 trend_only=trend["max_drawdown"]),
        "days_in_btc": spread(table.longer_days_in_btc),
        "bought_in_the_first_year": int((table.longer_first_year_days_in_btc > 0).sum()),
        "most_days_held_in_the_first_year": int(table.longer_first_year_days_in_btc.max()),
        "highest_probability_in_the_first_year":
            spread(table.longer_first_year_highest_probability),
        "auc": spread(table.longer_auc),
        "own_copies": copies_summary(table, "longer"),
    }


def score_summary(scores, shifted):
    """
    The forecast scores of a table of reruns, against the range that the
    published run's shifted forecasts reach (when there is one).
    """
    if shifted is None:
        return spread(scores)
    return describe(scores, top_of_shifted_range=shifted["high"],
                    bottom_of_shifted_range=shifted["low"])


# ------------------------------------------------------------------ everything
MAIN_COLUMNS = ["total_return", "sharpe", "max_drawdown", "trades", "days_in_btc", "since_freeze",
                "total_return_no_cash", "auc_tuned", "auc_since", "days_position_differs"]
EARLIER_COLUMNS = ["earlier_total_return", "earlier_sharpe", "earlier_max_drawdown",
                   "earlier_trades", "earlier_days_in_btc", "earlier_total_return_no_cash",
                   "earlier_auc"]
# only for the random pairs: each run against copies of its own forecasts, and from 2017
PAIR_COLUMNS = ["earlier_copies_total_return", "earlier_copies_sharpe",
                "earlier_copies_max_drawdown", "earlier_copies_days_in_btc",
                "longer_total_return", "longer_sharpe", "longer_max_drawdown", "longer_trades",
                "longer_days_in_btc", "longer_first_year_days_in_btc",
                "longer_first_year_highest_probability", "longer_auc",
                "longer_copies_total_return", "longer_copies_sharpe",
                "longer_copies_max_drawdown", "longer_copies_days_in_btc"]


def evaluate(btc, vix, seeds=range(100), phases=range(regime.RETRAIN_INTERVAL), pairs=200,
             nudge_runs=10, daily=True, freeze=regime.FREEZE_DATE, jobs=1, log=print):
    """
    Everything in the module docstring. `seeds` and `phases` are the values
    tried one at a time; `pairs` is how many random (seed, phase) pairs are
    tried together, or a list of pairs; `nudge_runs` is how many times the
    prices are nudged at each size in NUDGES.
    """
    seeds, phases = list(seeds), list(phases)
    pairs = random_pairs(pairs) if isinstance(pairs, int) else list(pairs)
    data = regime.prepare(btc, vix)
    early = earlier_days(data)

    log("the published run and the simple alternatives")
    test, probs, refits = regime.walk_forward(data)
    runs = simple_rules(test, probs)
    curve, positions = runs["rules"]
    f = freeze_position(test.index, freeze)
    freeze_day = test.index[f]
    rows = {name: two_windows(c, p, freeze) for name, (c, p) in runs.items()}
    tuned, since = rows["rules"]["tuned"], rows["rules"]["since_freeze"]
    trend = rows["trend_only"]

    # 2018 to 2020, and the same started in 2017. "As published" there means: the
    # published seed, with the refit days of the published backtest counted back from
    # 1 January 2021.
    early_test, early_probs, early_refits, carried, early_runs = \
        published_on_earlier_days(early, EARLIER_START)
    early_rows = {name: whole_window(c, p) for name, (c, p) in early_runs.items()}
    long_test, long_probs, long_refits, long_carried, long_runs = \
        published_on_earlier_days(early, LONGER_START)
    long_rows = {name: whole_window(c, p) for name, (c, p) in long_runs.items()}
    year = days_before(long_test.index, EARLIER_START)      # the days of that extra year
    first_year = {
        **first_days(long_test, long_probs, *long_runs["rules"], year),
        # how much data each model of that year was fitted on
        "refits": [{"day": day.strftime("%Y-%m-%d"),
                    "training_rows": int(len(regime.training_rows(early, day)))}
                   for day, _ in long_refits if day < pd.Timestamp(EARLIER_START)]}

    log("forecast skill, shifted forecasts, trades, thresholds")
    skill = {"tuned": forecast_skill(test, probs, 0, f),
             "since_freeze": forecast_skill(test, probs, f, len(test)),
             "tuned_with_shifted_forecasts": shifted_auc(test, probs, 0, f),
             "since_freeze_with_shifted_forecasts": shifted_auc(test, probs, f, len(test)),
             "earlier": forecast_skill(early_test, early_probs, 0, len(early_test)),
             "earlier_with_shifted_forecasts": shifted_auc(early_test, early_probs, 0,
                                                           len(early_test)),
             "longer": forecast_skill(long_test, long_probs, 0, len(long_test)),
             "longer_with_shifted_forecasts": shifted_auc(long_test, long_probs, 0, len(long_test))}
    shifts = shifted_forecasts(test, probs, tuned_and_since(freeze))
    early_shifts = shifted_forecasts(early_test, early_probs, whole)
    long_shifts = shifted_forecasts(long_test, long_probs, whole)
    trips = round_trips(curve, positions)
    grid = threshold_grid(test, probs, freeze)

    log(f"{len(seeds)} seeds, {len(phases)} start days, {len(pairs)} random pairs of both, "
        f"{nudge_runs} nudges at each of {len(NUDGES)} sizes"
        + (", the daily refit" if daily else "") + f" ({jobs} at a time)")
    # the daily refit is one long task; it goes first so that it starts straight away
    tasks = ([(refitted_daily, (data, freeze))] if daily else []) \
        + [(rerun, (data, freeze, positions, seed, 0, carried, True)) for seed in seeds] \
        + [(rerun, (data, freeze, positions, PUBLISHED_SEED, phase, phase)) for phase in phases] \
        + [(rerun, (data, freeze, positions, seed, phase, phase, True, True))
           for seed, phase in pairs] \
        + [(nudged_run, (btc, vix, freeze, scale, draw, probs, positions))
           for scale in NUDGES for draw in range(nudge_runs)]
    results = run_many(tasks, jobs)
    if daily:
        rows["rules_refitted_daily"] = results.pop(0)
    seed_results = results[:len(seeds)]
    phase_results = results[len(seeds):len(seeds) + len(phases)]
    pair_results = results[len(seeds) + len(phases):len(seeds) + len(phases) + len(pairs)]
    nudge_rows = results[len(seeds) + len(phases) + len(pairs):]

    columns = MAIN_COLUMNS + EARLIER_COLUMNS
    seed_table = pd.DataFrame([row for row, _ in seed_results], columns=["seed"] + columns)
    phase_table = pd.DataFrame([row for row, _ in phase_results], columns=["phase"] + columns)
    pair_table = pd.DataFrame([row for row, _ in pair_results],
                              columns=["seed", "phase"] + columns + PAIR_COLUMNS)
    others = [kept["probs"] for row, kept in seed_results if row["seed"] != PUBLISHED_SEED]
    change = np.abs(np.array(others) - probs) if others else None
    other_seeds = seed_table[seed_table.seed != PUBLISHED_SEED]

    # does a pair that did well on the tuned days also do well on the other days?
    links = None
    if pairs:
        links = {"earlier": rank_link(pair_table.total_return, pair_table.earlier_total_return),
                 "since_freeze": rank_link(pair_table.total_return, pair_table.since_freeze)}

    log("the dashboard's health check")
    health = {"as_published": regime.health_check(
                  regime.prepare(btc[btc.index <= freeze_day], vix[vix.index <= freeze_day])),
              "latest": regime.health_check(data)}

    def reruns(table):
        """The summary of one table of reruns, in both long windows."""
        if not len(table):
            return None
        return {**table_summary(table, rows),
                "auc_tuned": score_summary(table.auc_tuned, skill["tuned_with_shifted_forecasts"]),
                "auc_since": score_summary(table.auc_since,
                                           skill["since_freeze_with_shifted_forecasts"]),
                "earlier": {**earlier_summary(table, early_rows),
                            "auc": score_summary(table.earlier_auc,
                                                 skill["earlier_with_shifted_forecasts"])}}

    summary = {
        "data": {"first_day": data.index[0].strftime("%Y-%m-%d"),
                 "last_day": data.index[-1].strftime("%Y-%m-%d"),
                 "test_start": test.index[0].strftime("%Y-%m-%d"),
                 "freeze_date": freeze_day.strftime("%Y-%m-%d"),
                 "days_tuned": tuned["days"], "days_since_freeze": since["days"],
                 "refits": int(len(refits)),
                 "btc_close": {"test_start": float(test['BTC'].iloc[0]),
                               "freeze_date": float(test['BTC'].iloc[f]),
                               "last_day": float(test['BTC'].iloc[-1])}},
        "rows": rows,
        "seeds": {**reruns(seed_table),
                  "days_position_differs":
                      spread(other_seeds.days_position_differs) if len(other_seeds) else None},
        "phases": reruns(phase_table),
        "random_pairs": {**reruns(pair_table),
                         "earlier_own_copies": copies_summary(pair_table, "earlier"),
                         "longer": longer_summary(pair_table, long_rows),
                         "rank_correlation_with_tuned_return": links} if pairs else None,
        "thresholds": threshold_summary(grid, trend["tuned"]["total_return"]),
        "shifted_forecasts": shift_summary(
            shifts, tuned, trend["tuned"],
            since={"published": since["total_return"],
                   "trend_only": trend["since_freeze"]["total_return"]}),
        "earlier": {
            "first_day": early_test.index[0].strftime("%Y-%m-%d"),
            "last_day": early_test.index[-1].strftime("%Y-%m-%d"),
            "days": early_rows["rules"]["days"],
            "refits": int(len(early_refits)),
            "first_training_rows": int(len(regime.training_rows(early, early_test.index[0]))),
            "carried_back_phase": int(carried),
            "first_refit_on_the_published_calendar":
                early_test.index[carried].strftime("%Y-%m-%d"),
            "rows": early_rows,
            "shifted_forecasts": shift_summary(early_shifts, early_rows["rules"],
                                               early_rows["trend_only"]),
            "one_year_longer": {
                "first_day": long_test.index[0].strftime("%Y-%m-%d"),
                "days": long_rows["rules"]["days"],
                "first_training_rows": int(len(regime.training_rows(early, long_test.index[0]))),
                "carried_back_phase": int(long_carried),
                "rows": long_rows,
                "shifted_forecasts": shift_summary(long_shifts, long_rows["rules"],
                                                   long_rows["trend_only"]),
                "first_year": first_year},
        },
        "forecast_skill": skill,
        "probabilities": {
            "percentile_5": float(np.percentile(probs, 5)),
            "median": float(np.median(probs)),
            "percentile_95": float(np.percentile(probs, 95)),
            "share_above_buy": float((probs > regime.BUY_ABOVE).mean()),
            "share_between": float(((probs >= regime.SELL_BELOW) & (probs <= regime.BUY_ABOVE)).mean()),
            "share_below_sell": float((probs < regime.SELL_BELOW).mean()),
            "median_change_with_another_seed": float(np.median(change)) if others else None,
            "percentile_90_change_with_another_seed":
                float(np.percentile(change, 90)) if others else None,
        },
        "trades": trade_summary(trips, curve, freeze),
        "since_freeze_against_the_filter":
            against_the_filter(test, probs, positions, runs["trend_only"][1], f),
        "health_check": health,
        "nudged_prices": nudge_summary(nudge_rows, tuned["total_return"]),
    }
    tables = {"seeds": seed_table, "phases": phase_table, "random_pairs": pair_table,
              "thresholds": grid, "trades": trips}
    curves = {"tuned": {name: c for name, (c, _) in runs.items()},
              "earlier": {name: c for name, (c, _) in early_runs.items()},
              "pairs_tuned": [kept["curve"] for _, kept in pair_results],
              "pairs_earlier": [kept["earlier_curve"] for _, kept in pair_results]}
    return summary, tables, curves


# ---------------------------------------------------------------------- charts
EQUITY_LINES = (("rules", "the rules as published", "#1f4e78", 2.0),
                ("trend_only", "200-day trend filter alone", "#c0504d", 1.4),
                ("buy_and_hold", "BTC, bought and held", "#4f4f4f", 1.0))
EQUITY_TITLES = ("2018 to 2020: no backtest ever covered these years",
                 "2021 on: tuned on until the dashed line, then frozen")


def equity_figure(curves, freeze):
    """Growth of 1 in the earlier window (left) and from the start of the tuned backtest (right)."""
    lengths = [len(curves["earlier"]["rules"]), len(curves["tuned"]["rules"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": lengths})
    for ax, name, pairs, title in ((axes[0], "earlier", "pairs_earlier", EQUITY_TITLES[0]),
                                   (axes[1], "tuned", "pairs_tuned", EQUITY_TITLES[1])):
        for k, curve in enumerate(curves[pairs]):
            ax.plot(curve.index, curve / curve.iloc[0], color="#b8b8b8", linewidth=0.5,
                    label="the rules, random seed and start day" if k == 0 else None)
        for key, label, color, width in EQUITY_LINES:
            curve = curves[name][key]
            ax.plot(curve.index, curve / curve.iloc[0], color=color, linewidth=width, label=label)
        ax.set_yscale("log")
        low, high = ax.get_ylim()
        ax.set_yticks([tick for tick in (0.125, 0.25, 0.5, 1, 2, 3, 4, 6, 8) if low <= tick <= high])
        ax.set_yticks([], minor=True)
        ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
    axes[1].axvline(pd.Timestamp(freeze), color="black", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("growth of 1 (log scale)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def thresholds_figure(grid):
    """Total return on the tuned days for each pair of thresholds: buy threshold up, sell threshold across."""
    table = grid.pivot(index="buy_above", columns="sell_below", values="total_return")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    image = ax.imshow(table.values * 100, origin="lower", cmap="YlGnBu", aspect="auto")
    dark = np.nanmin(table.values) + 0.6 * (np.nanmax(table.values) - np.nanmin(table.values))
    ax.set_xticks(range(len(table.columns)), [f"{c:.2f}" for c in table.columns])
    ax.set_yticks(range(len(table.index)), [f"{r:.2f}" for r in table.index])
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.values[i, j]
            if not np.isnan(value):
                published = (table.index[i] == regime.BUY_ABOVE
                             and table.columns[j] == regime.SELL_BELOW)
                ax.text(j, i, f"{100 * value:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if value > dark else "black",
                        fontweight="bold" if published else "normal",
                        bbox=dict(boxstyle="square,pad=0.25", fill=False) if published else None)
    ax.set_xlabel("sell when the probability falls below")
    ax.set_ylabel("buy when the probability rises above")
    ax.set_title("Total return on the tuned days (%), by threshold. Boxed: the published pair")
    fig.colorbar(image, ax=ax, label="%")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------ main
SETTINGS = {
    "full": dict(seeds=range(100), phases=range(regime.RETRAIN_INTERVAL), pairs=200,
                 nudge_runs=10, daily=True),
    "quick": dict(seeds=[0, 1, 2, 3, PUBLISHED_SEED], phases=range(6), pairs=8, nudge_runs=2,
                  daily=False),
}


def output_folder(out, quick):
    """results/ is tracked and holds the full run; a quick run must not overwrite it."""
    return out or ("results_quick" if quick else "results")


def default_jobs():
    """Leave two cores free, and use eight at most."""
    return max(1, min(8, (os.cpu_count() or 1) - 2))


def file_md5(path):
    with open(path, "rb") as handle:
        return hashlib.md5(handle.read()).hexdigest()


def made_with():
    import sklearn
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__}


def write_outputs(out, summary, tables, curves):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    for name, table in tables.items():
        decimals = {column: 6 for column in table.select_dtypes("float").columns}
        table.round(decimals).to_csv(os.path.join(out, f"{name}.csv"), index=False,
                                     lineterminator="\n")
    for name, figure in (("equity", equity_figure(curves, summary["data"]["freeze_date"])),
                         ("thresholds", thresholds_figure(tables["thresholds"]))):
        figure.savefig(os.path.join(out, f"{name}.png"), dpi=150)
        plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--end", default=None, help="use prices up to and including this day")
    parser.add_argument("--out", default=None,
                        help="output folder (default: results, or results_quick with --quick)")
    parser.add_argument("--cache", default="data_cache")
    parser.add_argument("--jobs", type=int, default=default_jobs(),
                        help="processes to use for the reruns (default: %(default)s)")
    parser.add_argument("--quick", action="store_true",
                        help="5 seeds, 6 start days, 8 pairs, 2 nudges of each size, no daily refit")
    args = parser.parse_args(argv)
    out = output_folder(args.out, args.quick)

    btc, vix = regime.load_prices(args.end, args.cache)
    summary, tables, curves = evaluate(btc, vix, jobs=args.jobs,
                                       **SETTINGS["quick" if args.quick else "full"])
    last = btc.index[-1]
    summary["prices"] = {name: {"file": f"{name}_to_{last:%Y-%m-%d}.csv",
                                "md5": file_md5(os.path.join(args.cache, f"{name}_to_{last:%Y-%m-%d}.csv"))}
                         for name in regime.TICKERS}
    summary["made_with"] = made_with()
    write_outputs(out, summary, tables, curves)
    print(f"wrote summary.json, five tables and two charts to {out}/")


if __name__ == "__main__":
    main()
