"""
The committed results.

First, that the files in results/ agree with each other: the counts in
summary.json are rebuilt here from the CSV tables. Then, on a machine that
still has the price files the results were made from, that running the code
again gives the same numbers. (The prices are Yahoo's and are not in the
repository, so that last test is skipped elsewhere.)
"""

import json

import numpy as np
import pandas as pd
import pytest

import evaluate
import regime
from conftest import ROOT

RESULTS = ROOT / "results"
S = json.loads((RESULTS / "summary.json").read_text())
SEEDS = pd.read_csv(RESULTS / "seeds.csv")
PHASES = pd.read_csv(RESULTS / "phases.csv")
PAIRS = pd.read_csv(RESULTS / "random_pairs.csv")
GRID = pd.read_csv(RESULTS / "thresholds.csv")
TRADES = pd.read_csv(RESULTS / "trades.csv", parse_dates=["entry", "exit"])
ROUNDING = 6e-7          # the tables are written to six decimals
TUNED, SINCE = S["rows"]["rules"]["tuned"], S["rows"]["rules"]["since_freeze"]
EARLY = S["earlier"]["rows"]
LONGER = S["earlier"]["one_year_longer"]
TABLES = (("seeds", SEEDS), ("phases", PHASES), ("random_pairs", PAIRS))


def counted(values, benchmark):
    """above / level / below, allowing for the tables' rounding."""
    values = np.asarray(values, dtype=float)
    level = np.abs(values - benchmark) <= ROUNDING
    return {"above": int(((values > benchmark) & ~level).sum()), "level": int(level.sum()),
            "below": int(((values < benchmark) & ~level).sum())}


def check_column(summary, values, **benchmarks):
    assert summary["min"] == pytest.approx(values.min(), abs=ROUNDING)
    assert summary["median"] == pytest.approx(values.median(), abs=ROUNDING)
    assert summary["max"] == pytest.approx(values.max(), abs=ROUNDING)
    assert {key for key in summary if key.startswith("versus_")} == {f"versus_{name}" for name in benchmarks}
    assert summary.get("benchmarks", {}) == pytest.approx(benchmarks, abs=1e-12)
    for name, benchmark in benchmarks.items():
        assert summary[f"versus_{name}"] == counted(values, benchmark), name


def test_the_tables_hold_the_runs_they_should():
    assert list(SEEDS["seed"]) == list(range(100))
    assert list(PHASES["phase"]) == list(range(60))
    assert list(zip(PAIRS["seed"], PAIRS["phase"])) == evaluate.random_pairs(200)
    columns = evaluate.MAIN_COLUMNS + evaluate.EARLIER_COLUMNS
    assert list(SEEDS.columns) == ["seed"] + columns and list(PHASES.columns) == ["phase"] + columns
    assert list(PAIRS.columns) == ["seed", "phase"] + columns + evaluate.PAIR_COLUMNS
    assert len(GRID) == 85 and (GRID["sell_below"] < GRID["buy_above"]).all()
    for name, table in TABLES:
        assert S[name]["count"] == S[name]["earlier"]["count"] == len(table)
    assert S["thresholds"]["count"] == 85 and S["thresholds"]["neighbours"] == 8
    for table in (SEEDS, PHASES, PAIRS, GRID, TRADES):
        assert not table.isna().any().any()


def test_the_published_run_is_the_same_in_every_table():
    published = [SEEDS[SEEDS.seed == 42].iloc[0], PHASES[PHASES.phase == 0].iloc[0],
                 GRID[(GRID.buy_above == 0.51) & (GRID.sell_below == 0.46)].iloc[0]]
    for row in published:
        assert row["total_return"] == pytest.approx(TUNED["total_return"], abs=ROUNDING)
        assert row["sharpe"] == pytest.approx(TUNED["sharpe"], abs=ROUNDING)
        assert row["max_drawdown"] == pytest.approx(TUNED["max_drawdown"], abs=ROUNDING)
        assert row["since_freeze"] == pytest.approx(SINCE["total_return"], abs=ROUNDING)
    for row in published[:2]:
        assert row["trades"] == TUNED["trades"] and row["days_position_differs"] == 0.0
        assert row["auc_tuned"] == pytest.approx(S["forecast_skill"]["tuned"]["auc"], abs=ROUNDING)
        assert row["total_return_no_cash"] == pytest.approx(
            S["rows"]["rules_if_cash_earned_nothing"]["tuned"]["total_return"], abs=ROUNDING)
    # in 2018 to 2020 the published run is the published seed on the calendar carried back
    # (day 16 there); start day 0 is the cycle restarted on 1 January 2018
    assert S["earlier"]["carried_back_phase"] == 16
    seed_42, day_0, day_16 = published[0], published[1], PHASES[PHASES.phase == 16].iloc[0]
    for row in (seed_42, day_16):
        assert row["earlier_total_return"] == pytest.approx(EARLY["rules"]["total_return"], abs=ROUNDING)
        assert row["earlier_max_drawdown"] == pytest.approx(EARLY["rules"]["max_drawdown"], abs=ROUNDING)
        assert row["earlier_auc"] == pytest.approx(S["forecast_skill"]["earlier"]["auc"], abs=ROUNDING)
    assert day_0["earlier_total_return"] == pytest.approx(
        EARLY["rules_cycle_restarted"]["total_return"], abs=ROUNDING)
    assert day_0["earlier_total_return"] != pytest.approx(day_16["earlier_total_return"], abs=0.01)


def test_the_counts_in_the_summary_can_be_rebuilt_from_the_tables():
    rows, skill = S["rows"], S["forecast_skill"]
    trend, hold = rows["trend_only"], rows["buy_and_hold"]
    for name, table in TABLES:
        summary = S[name]
        check_column(summary["total_return"], table.total_return, published=TUNED["total_return"],
                     trend_only=trend["tuned"]["total_return"], buy_and_hold=hold["tuned"]["total_return"])
        check_column(summary["sharpe"], table.sharpe, published=TUNED["sharpe"],
                     trend_only=trend["tuned"]["sharpe"], buy_and_hold=hold["tuned"]["sharpe"])
        check_column(summary["max_drawdown"], table.max_drawdown, published=TUNED["max_drawdown"],
                     trend_only=trend["tuned"]["max_drawdown"])
        check_column(summary["since_freeze"], table.since_freeze, published=SINCE["total_return"],
                     trend_only=trend["since_freeze"]["total_return"])
        check_column(summary["days_in_btc"], table.days_in_btc)
        check_column(summary["total_return_no_cash"], table.total_return_no_cash,
                     published=rows["rules_if_cash_earned_nothing"]["tuned"]["total_return"],
                     trend_only=rows["trend_only_if_cash_earned_nothing"]["tuned"]["total_return"],
                     buy_and_hold=hold["tuned"]["total_return"])

        early = summary["earlier"]
        check_column(early["total_return"], table.earlier_total_return,
                     published=EARLY["rules"]["total_return"],
                     trend_only=EARLY["trend_only"]["total_return"],
                     buy_and_hold=EARLY["buy_and_hold"]["total_return"])
        check_column(early["sharpe"], table.earlier_sharpe, published=EARLY["rules"]["sharpe"],
                     trend_only=EARLY["trend_only"]["sharpe"], buy_and_hold=EARLY["buy_and_hold"]["sharpe"])
        check_column(early["max_drawdown"], table.earlier_max_drawdown,
                     published=EARLY["rules"]["max_drawdown"],
                     trend_only=EARLY["trend_only"]["max_drawdown"])
        check_column(early["days_in_btc"], table.earlier_days_in_btc)
        check_column(early["total_return_no_cash"], table.earlier_total_return_no_cash,
                     published=EARLY["rules_if_cash_earned_nothing"]["total_return"],
                     trend_only=EARLY["trend_only_if_cash_earned_nothing"]["total_return"],
                     buy_and_hold=EARLY["buy_and_hold"]["total_return"])
        for scores, column, key in ((early["auc"], table.earlier_auc, "earlier"),
                                    (summary["auc_tuned"], table.auc_tuned, "tuned"),
                                    (summary["auc_since"], table.auc_since, "since_freeze")):
            shifted = skill[f"{key}_with_shifted_forecasts"]
            check_column(scores, column, top_of_shifted_range=shifted["high"],
                         bottom_of_shifted_range=shifted["low"])
    check_column(S["seeds"]["days_position_differs"], SEEDS.days_position_differs[SEEDS.seed != 42])

    links = S["random_pairs"]["rank_correlation_with_tuned_return"]
    assert links["earlier"] == pytest.approx(
        PAIRS.total_return.corr(PAIRS.earlier_total_return, method="spearman"), abs=1e-3)
    assert links["since_freeze"] == pytest.approx(
        PAIRS.total_return.corr(PAIRS.since_freeze, method="spearman"), abs=1e-3)
    # the published run against its own copies: the benchmark is the published run itself
    for shifted, published in ((S["shifted_forecasts"], TUNED), (S["earlier"]["shifted_forecasts"],
                                                                 EARLY["rules"]),
                               (LONGER["shifted_forecasts"], LONGER["rows"]["rules"])):
        for key in ("total_return", "sharpe", "max_drawdown"):
            assert shifted[key]["benchmarks"]["published"] == published[key]
            counts = shifted[key]["versus_published"]
            assert counts["above"] + counts["level"] + counts["below"] == shifted["shifts"]


def test_each_rerun_against_its_own_copies_and_from_2017():
    pairs = S["random_pairs"]
    for prefix, summary in (("earlier", pairs["earlier_own_copies"]),
                            ("longer", pairs["longer"]["own_copies"])):
        assert set(summary) == {"total_return", "sharpe", "max_drawdown", "days_in_btc"}
        for key, value in summary.items():
            check_column(value, PAIRS[f"{prefix}_copies_{key}"])
            assert 0 <= value["min"] <= value["max"] <= 1
    rows = LONGER["rows"]
    longer = pairs["longer"]
    assert longer["count"] == 200
    check_column(longer["total_return"], PAIRS.longer_total_return,
                 published=rows["rules"]["total_return"], trend_only=rows["trend_only"]["total_return"],
                 buy_and_hold=rows["buy_and_hold"]["total_return"])
    check_column(longer["sharpe"], PAIRS.longer_sharpe, published=rows["rules"]["sharpe"],
                 trend_only=rows["trend_only"]["sharpe"], buy_and_hold=rows["buy_and_hold"]["sharpe"])
    check_column(longer["max_drawdown"], PAIRS.longer_max_drawdown,
                 published=rows["rules"]["max_drawdown"], trend_only=rows["trend_only"]["max_drawdown"])
    check_column(longer["days_in_btc"], PAIRS.longer_days_in_btc)
    check_column(longer["auc"], PAIRS.longer_auc)
    assert longer["bought_in_the_first_year"] == int((PAIRS.longer_first_year_days_in_btc > 0).sum())
    assert longer["most_days_held_in_the_first_year"] == PAIRS.longer_first_year_days_in_btc.max()
    check_column(longer["highest_probability_in_the_first_year"],
                 PAIRS.longer_first_year_highest_probability)
    # a rerun bought in 2017 exactly when its probability got above the buy threshold that year
    bought = PAIRS.longer_first_year_days_in_btc > 0
    assert (PAIRS.longer_first_year_highest_probability[bought] > 0.51).all()
    # a run that never held BTC in 2017 cannot have held it on more than three of every four days
    assert (PAIRS.longer_days_in_btc[PAIRS.longer_first_year_days_in_btc == 0] < 0.76).all()


def test_the_threshold_summary_can_be_rebuilt_from_its_table():
    summary = S["thresholds"]
    check_column(summary["total_return"], GRID.total_return, published=TUNED["total_return"],
                 trend_only=S["rows"]["trend_only"]["tuned"]["total_return"])
    check_column(summary["sharpe"], GRID.sharpe, published=TUNED["sharpe"])
    near = GRID[GRID.buy_above.isin([0.50, 0.51, 0.52]) & GRID.sell_below.isin([0.45, 0.46, 0.47])
                & ~((GRID.buy_above == 0.51) & (GRID.sell_below == 0.46))]
    assert len(near) == 8
    check_column(summary["neighbours_total_return"], near.total_return, published=TUNED["total_return"])
    check_column(summary["neighbours_sharpe"], near.sharpe, published=TUNED["sharpe"])


def test_the_trade_summary_can_be_rebuilt_from_its_table():
    done = TRADES[TRADES["exit"] <= S["data"]["freeze_date"]].sort_values("return", ascending=False)
    summary = S["trades"]
    assert summary["count"] == len(done) and summary["winners"] == int((done["return"] > 0).sum())
    assert summary["median_days"] == done["days"].median()
    best = done.iloc[0]
    assert summary["best"] == {"entry": f"{best['entry']:%Y-%m-%d}", "exit": f"{best['exit']:%Y-%m-%d}",
                               "return": pytest.approx(best["return"], abs=ROUNDING)}
    assert summary["best_three_returns"] == pytest.approx(list(done["return"].head(3)), abs=ROUNDING)
    whole = np.log(1 + TUNED["total_return"])
    assert summary["best_share_of_growth"] == pytest.approx(np.log1p(best["return"]) / whole, abs=1e-5)
    assert summary["best_three_share_of_growth"] == pytest.approx(
        np.log1p(done["return"].head(3)).sum() / whole, abs=1e-5)
    assert summary["all_but_best_three_return"] == pytest.approx(
        np.expm1(np.log1p(done["return"].iloc[3:]).sum()), abs=1e-4)
    # trades and round trips tell the same story: every stay is one buy and one sell
    assert TUNED["trades"] == 2 * len(done)
    assert (TRADES["exit"] > TRADES["entry"]).all() and (TRADES["days"] >= 1).all()
    # the switches since the freeze are the stays that the table shows after it
    later = TRADES[TRADES["exit"] > S["data"]["freeze_date"]]
    switches = S["since_freeze_against_the_filter"]["switches"]
    assert [s["day"] for s in switches if s["to"] == "BTC"] == [f"{d:%Y-%m-%d}" for d in later["entry"]]
    assert [s["day"] for s in switches if s["to"] == "cash"] == [f"{d:%Y-%m-%d}" for d in later["exit"]]
    assert len(switches) == SINCE["trades"]


def test_the_windows_fit_together():
    d = S["data"]
    assert d["test_start"] == "2021-01-01" and d["freeze_date"] == regime.FREEZE_DATE
    span = (pd.Timestamp(d["last_day"]) - pd.Timestamp(d["test_start"])).days
    assert d["days_tuned"] + d["days_since_freeze"] == span
    assert TUNED["days"] == d["days_tuned"] and SINCE["days"] == d["days_since_freeze"]
    assert S["earlier"]["days"] == (pd.Timestamp("2020-12-31") - pd.Timestamp("2018-01-01")).days
    assert S["earlier"]["first_refit_on_the_published_calendar"] == "2018-01-17"
    hold = S["rows"]["buy_and_hold"]
    close = d["btc_close"]
    assert hold["tuned"]["total_return"] == pytest.approx(close["freeze_date"] / close["test_start"] - 1)
    assert hold["since_freeze"]["total_return"] == pytest.approx(close["last_day"] / close["freeze_date"] - 1)
    cash = S["rows"]["cash"]
    assert cash["tuned"]["total_return"] == pytest.approx((1 + 0.04 / 365) ** d["days_tuned"] - 1)
    assert cash["since_freeze"]["total_return"] == pytest.approx(
        (1 + 0.04 / 365) ** d["days_since_freeze"] - 1)
    assert EARLY["cash"]["total_return"] == pytest.approx((1 + 0.04 / 365) ** S["earlier"]["days"] - 1)
    # paying nothing on cash can only lower a result, and leaves the positions alone
    for rows in (EARLY, {name: row["tuned"] for name, row in S["rows"].items()}):
        for name in ("rules", "trend_only"):
            with_cash, without = rows[name], rows[f"{name}_if_cash_earned_nothing"]
            assert without["total_return"] < with_cash["total_return"]
            assert without["days_in_btc"] == with_cash["days_in_btc"]
            assert without["trades"] == with_cash["trades"]
    year = LONGER["first_year"]
    assert year["days"] == 365 and [r["day"][:4] for r in year["refits"]] == ["2017"] * len(year["refits"])
    assert year["refits"][0]["training_rows"] == LONGER["first_training_rows"]
    assert LONGER["first_day"] == "2017-01-01" and LONGER["carried_back_phase"] == 21
    assert LONGER["days"] == (pd.Timestamp("2020-12-31") - pd.Timestamp("2017-01-01")).days
    assert year["refits"][1]["day"] == "2017-01-22"          # day 21: the published calendar
    # buying and holding from 2017 is the 2017 rise on top of (almost exactly) the 2018-2020 one
    both = (1 + year["buy_and_hold"]) * (1 + EARLY["buy_and_hold"]["total_return"])
    assert LONGER["rows"]["buy_and_hold"]["total_return"] + 1 == pytest.approx(both, rel=0.1)


def test_the_nudged_runs_are_ten_of_each_size():
    nudged = S["nudged_prices"]
    assert [entry["relative_size"] for entry in nudged] == list(evaluate.NUDGES)
    for entry in nudged:
        assert entry["runs"] == 10
        changed = entry["runs_with_a_different_position"]
        assert 0 <= changed <= 10
        # ahead and behind are counted among the runs that changed a position
        assert entry["of_those_ahead_of_published"] + entry["of_those_behind_published"] <= changed
        assert entry["total_return"]["min"] <= entry["total_return"]["median"] <= entry["total_return"]["max"]
    tiniest = nudged[0]
    assert tiniest["runs_with_a_different_position"] == 0
    assert tiniest["of_those_ahead_of_published"] == tiniest["of_those_behind_published"] == 0
    assert tiniest["total_return"]["min"] == pytest.approx(TUNED["total_return"], rel=1e-6)
    assert tiniest["total_return"]["max"] == pytest.approx(TUNED["total_return"], rel=1e-6)
    # a larger nudge changes more
    assert nudged[1]["runs_with_a_different_position"] <= nudged[2]["runs_with_a_different_position"]
    assert nudged[1]["largest_probability_change"] <= nudged[2]["largest_probability_change"]


def test_the_charts_are_real_images_and_the_versions_are_the_pinned_ones():
    for name in ("equity.png", "thresholds.png"):
        data = (RESULTS / name).read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 50_000
    pinned = dict(line.split("==") for line in (ROOT / "requirements-lock.txt").read_text().split()
                  if "==" in line)
    for package in ("scikit-learn", "numpy", "pandas"):
        assert S["made_with"][package] == pinned[package], package
    assert S["made_with"]["python"].startswith("3.13")
    for name in ("BTC", "VIX"):
        assert S["prices"][name]["file"] == f"{name}_to_{S['data']['last_day']}.csv"
        assert len(S["prices"][name]["md5"]) == 32


def cached_prices():
    paths = {name: ROOT / "data_cache" / S["prices"][name]["file"] for name in ("BTC", "VIX")}
    if not all(path.exists() for path in paths.values()):
        return None
    if any(evaluate.file_md5(path) != S["prices"][name]["md5"] for name, path in paths.items()):
        return None
    return regime.load_prices(S["data"]["last_day"], str(ROOT / "data_cache"))


def same(found, committed, path=""):
    """Every number in `committed` (a piece of summary.json) is what the code gives now."""
    if isinstance(committed, dict):
        assert set(found) == set(committed), path
        for key in committed:
            same(found[key], committed[key], f"{path}/{key}")
    elif isinstance(committed, list):
        assert len(found) == len(committed), path
        for k, (a, b) in enumerate(zip(found, committed)):
            same(a, b, f"{path}[{k}]")
    elif isinstance(committed, float):
        assert found == pytest.approx(committed, rel=1e-12, abs=1e-12), path
    else:
        assert found == committed, path


def test_running_the_code_again_on_the_same_prices_gives_the_committed_results():
    prices = cached_prices()
    if prices is None:
        pytest.skip("the price files behind results/ are not on this machine")
    btc, vix = prices
    freeze = regime.FREEZE_DATE
    data = regime.prepare(btc, vix)
    early = evaluate.earlier_days(data)
    test, probs, refits = regime.walk_forward(data)
    runs = evaluate.simple_rules(test, probs)
    curve, positions = runs["rules"]
    f = evaluate.freeze_position(test.index, freeze)
    for name, (c, p) in runs.items():
        same(evaluate.two_windows(c, p, freeze), S["rows"][name], name)

    early_test, early_probs, _, carried, early_runs = evaluate.published_on_earlier_days(
        early, evaluate.EARLIER_START)
    assert carried == 16 and set(early_runs) == set(EARLY)
    for name, (c, p) in early_runs.items():
        same(evaluate.whole_window(c, p), EARLY[name], f"earlier/{name}")
    long_test, long_probs, long_refits, long_carried, long_runs = evaluate.published_on_earlier_days(
        early, evaluate.LONGER_START)
    assert long_carried == 21 and set(long_runs) == set(LONGER["rows"])
    for name, (c, p) in long_runs.items():
        same(evaluate.whole_window(c, p), LONGER["rows"][name], f"longer/{name}")
    same(evaluate.first_days(long_test, long_probs, *long_runs["rules"], 365),
         {key: value for key, value in LONGER["first_year"].items() if key != "refits"}, "first year")

    skill = S["forecast_skill"]
    same(evaluate.forecast_skill(test, probs, 0, f), skill["tuned"], "skill/tuned")
    same(evaluate.forecast_skill(test, probs, f, len(test)), skill["since_freeze"], "skill/since")
    same(evaluate.shifted_auc(test, probs, 0, f), skill["tuned_with_shifted_forecasts"], "skill/shifted")
    same(evaluate.shifted_auc(test, probs, f, len(test)), skill["since_freeze_with_shifted_forecasts"],
         "skill/since shifted")
    same(evaluate.forecast_skill(early_test, early_probs, 0, len(early_test)), skill["earlier"],
         "skill/earlier")
    same(evaluate.shifted_auc(early_test, early_probs, 0, len(early_test)),
         skill["earlier_with_shifted_forecasts"], "skill/earlier shifted")

    same(evaluate.forecast_skill(long_test, long_probs, 0, len(long_test)), skill["longer"],
         "skill/longer")
    same(evaluate.shifted_auc(long_test, long_probs, 0, len(long_test)),
         skill["longer_with_shifted_forecasts"], "skill/longer shifted")

    shifts = evaluate.shifted_forecasts(test, probs, evaluate.tuned_and_since(freeze))
    same(evaluate.shift_summary(
        shifts, S["rows"]["rules"]["tuned"], S["rows"]["trend_only"]["tuned"],
        since={"published": SINCE["total_return"],
               "trend_only": S["rows"]["trend_only"]["since_freeze"]["total_return"]}),
        S["shifted_forecasts"], "shifted")
    early_shifts = evaluate.shifted_forecasts(early_test, early_probs, evaluate.whole)
    same(evaluate.shift_summary(early_shifts, EARLY["rules"], EARLY["trend_only"]),
         S["earlier"]["shifted_forecasts"], "earlier/shifted")
    long_shifts = evaluate.shifted_forecasts(long_test, long_probs, evaluate.whole)
    same(evaluate.shift_summary(long_shifts, LONGER["rows"]["rules"], LONGER["rows"]["trend_only"]),
         LONGER["shifted_forecasts"], "longer/shifted")

    grid = evaluate.threshold_grid(test, probs, freeze)
    pd.testing.assert_frame_equal(grid.round(6), GRID, check_exact=False, atol=1e-9)
    same(evaluate.threshold_summary(grid, S["rows"]["trend_only"]["tuned"]["total_return"]),
         S["thresholds"], "thresholds")
    trips = evaluate.round_trips(curve, positions)
    same(evaluate.trade_summary(trips, curve, freeze), S["trades"], "trades")
    assert len(trips) == len(TRADES)
    same(evaluate.against_the_filter(test, probs, positions, runs["trend_only"][1], f),
         S["since_freeze_against_the_filter"], "against the filter")
    same(regime.health_check(regime.prepare(btc[btc.index <= freeze], vix[vix.index <= freeze])),
         S["health_check"]["as_published"], "health")

    # a few of the reruns behind each table, every column
    for table, cases in ((SEEDS, [(0, 0, 16), (7, 0, 16), (99, 0, 16)]),
                         (PHASES, [(42, 13, 13), (42, 59, 59)]),
                         (PAIRS, [(s, p, p) for s, p in evaluate.random_pairs(200)[:2]])):
        for seed, phase, earlier_phase in cases:
            row, _ = evaluate.rerun(data, freeze, positions, seed, phase, earlier_phase, False,
                                    table is PAIRS)
            assert set(row) - {"seed", "phase"} <= set(table.columns)
            if table is SEEDS:
                committed = table[table.seed == seed].iloc[0]
            elif table is PHASES:
                committed = table[table.phase == phase].iloc[0]
            else:
                committed = table[(table.seed == seed) & (table.phase == phase)].iloc[0]
            for key in committed.index:
                assert row[key] == pytest.approx(committed[key], abs=ROUNDING), (seed, phase, key)

    # one nudged run of each size is inside the spread recorded for that size
    for entry in S["nudged_prices"]:
        run = evaluate.nudged_run(btc, vix, freeze, entry["relative_size"], 3, probs, positions)
        assert entry["total_return"]["min"] - 1e-12 <= run["total_return"] <= entry["total_return"]["max"] + 1e-12
        assert run["largest_probability_change"] <= entry["largest_probability_change"]
