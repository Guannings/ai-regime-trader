"""
The README's numbers against results/.

Every table row and every sentence that carries a figure in the README's
findings is rebuilt here from results/summary.json and must appear in the
README word for word. Rerunning evaluate.py on newer prices therefore fails
these tests until the README is brought up to date. The last tests guard the
statements that are written out by hand, and the quotations from the March
write-up.
"""

import json
import re
from datetime import datetime

import pytest

from conftest import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")
S = json.loads((ROOT / "results" / "summary.json").read_text())

ROWS, EARLY = S["rows"], S["earlier"]["rows"]
RULES, HOLD, TREND = ROWS["rules"], ROWS["buy_and_hold"], ROWS["trend_only"]
PAIRS, SEEDS, PHASES, GRID = S["random_pairs"], S["seeds"], S["phases"], S["thresholds"]
SHIFTS, EARLY_SHIFTS = S["shifted_forecasts"], S["earlier"]["shifted_forecasts"]
SKILL, TRADES = S["forecast_skill"], S["trades"]
HEALTH, HEALTH_NOW = S["health_check"]["as_published"], S["health_check"]["latest"]
NUDGES = {entry["relative_size"]: entry for entry in S["nudged_prices"]}
AGAINST = S["since_freeze_against_the_filter"]
LONGER = S["earlier"]["one_year_longer"]
OWN, FROM_2017 = PAIRS["earlier_own_copies"], PAIRS["longer"]
N = PAIRS["count"]


def pct(x, digits=1, sign=False):
    """12.3%, with a real minus sign, and a plus sign when asked."""
    text = f"{abs(100 * x):.{digits}f}%"
    if round(abs(100 * x), digits) == 0:
        return text
    if x < 0:
        return "−" + text
    return ("+" + text) if sign else text


def ret(x):
    """A return: always signed, thousands separated."""
    text = f"{abs(100 * x):,.1f}%"
    return ("−" if x < 0 else "+") + text


def signed(x, digits=2):
    return ("−" if x < 0 else "+") + f"{abs(x):.{digits}f}"


def day(text):
    d = datetime.strptime(text, "%Y-%m-%d")
    return f"{d.day} {d:%B %Y}"


def at_least(versus):
    return versus["above"] + versus["level"]


def share(count, total, digits=0):
    return f"{100 * count / total:.{digits}f}%"


def part_in(size):
    """1e-5 -> 'one part in 100,000'."""
    names = {1e-10: "ten billion", 1e-5: "100,000", 1e-4: "10,000"}
    return f"one part in {names[size]}"


LABELS = [("rules", "**The rules as published**¹"),
          ("typical", "The rules, typical rerun²"),
          ("trend_only", "In BTC above its 200-day average, otherwise cash (no model)"),
          ("buy_and_hold", "BTC, bought and held"),
          ("model_only", "The model without the 200-day filter"),
          ("cash", "Cash at 4% a year")]


def main_table():
    rows = []
    for key, label in LABELS:
        if key == "typical":
            cells = [ret(PAIRS["earlier"]["total_return"]["median"]),
                     pct(PAIRS["earlier"]["max_drawdown"]["median"]),
                     ret(PAIRS["total_return"]["median"]), pct(PAIRS["max_drawdown"]["median"]),
                     ret(PAIRS["since_freeze"]["median"])]
        else:
            cells = [ret(EARLY[key]["total_return"]), pct(EARLY[key]["max_drawdown"]),
                     ret(ROWS[key]["tuned"]["total_return"]), pct(ROWS[key]["tuned"]["max_drawdown"]),
                     ret(ROWS[key]["since_freeze"]["total_return"])]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return rows


def choices_table():
    def row(label, total, runs, ahead):
        return (f"| {label} | {runs} | {ret(total['min'])} / {ret(total['median'])} / "
                f"{ret(total['max'])} | {ahead} |")
    rows = [row("The model's random seed", SEEDS["total_return"], SEEDS["count"],
                SEEDS["total_return"]["versus_published"]["above"]),
            row("The day the 60-day refitting cycle starts", PHASES["total_return"], PHASES["count"],
                PHASES["total_return"]["versus_published"]["above"]),
            row("Both at once, drawn at random", PAIRS["total_return"], PAIRS["count"],
                PAIRS["total_return"]["versus_published"]["above"]),
            row("Either threshold moved by 0.01", GRID["neighbours_total_return"], GRID["neighbours"],
                GRID["neighbours_total_return"]["versus_published"]["above"])]
    for size in (1e-4, 1e-5, 1e-10):
        entry = NUDGES[size]
        changed = entry["runs_with_a_different_position"]
        rows.append(row(f"Every price changed by about {part_in(size)}", entry["total_return"],
                        f"{entry['runs']} ({changed if changed else 'none'} changed a position)",
                        entry["of_those_ahead_of_published"]))
    return rows


def skill_table():
    def row(label, key):
        s, shifted = SKILL[key], SKILL[f"{key}_with_shifted_forecasts"]
        return (f"| {label} | {pct(s['auc'])} | {pct(shifted['low'])} to {pct(shifted['high'])} | "
                f"{pct(s['balanced_accuracy'])} |")
    return [row("2018 to 2020", "earlier"), row("2021 to 18 March 2026 (tuned on)", "tuned"),
            row("Since the freeze", "since_freeze")]


def typical_table():
    early, tuned = PAIRS["earlier"], PAIRS

    def row(label, key, versus):
        return (f"| {label} | {early[key][versus]['above']} of {N} | "
                f"{tuned[key][versus]['above']} of {N} |")
    return [row("Returned more than the 200-day filter alone", "total_return", "versus_trend_only"),
            row("Returned more than buying and holding", "total_return", "versus_buy_and_hold"),
            row("Higher Sharpe ratio than the filter alone", "sharpe", "versus_trend_only"),
            row("Higher Sharpe ratio than buying and holding", "sharpe", "versus_buy_and_hold"),
            row("Smaller worst drawdown than the filter alone", "max_drawdown", "versus_trend_only")]


def sentences():
    d, tuned, since = S["data"], RULES["tuned"], RULES["since_freeze"]
    p = S["probabilities"]
    links = PAIRS["rank_correlation_with_tuned_return"]
    cash_free = ROWS["rules_if_cash_earned_nothing"]["tuned"]
    daily = ROWS["rules_refitted_daily"]
    earlier_shifted = SKILL["earlier_with_shifted_forecasts"]
    start_days = PHASES["earlier"]["total_return"]
    sale = next(s for s in AGAINST["switches"] if s["day"] == AGAINST["first_day"])
    year = LONGER["first_year"]
    late = year["refits"][-3:]
    no_cash, early_no_cash = PAIRS["total_return_no_cash"], PAIRS["earlier"]["total_return_no_cash"]
    long_rows, long_copies = LONGER["rows"], FROM_2017["own_copies"]
    return {
        # the opening
        "in_short":
            f"The headline ({ret(tuned['total_return'])} against {ret(HOLD['tuned']['total_return'])} "
            "for buying and holding) reproduces to the digit",
        "in_short_spread":
            f"the same rules return anywhere from {ret(PAIRS['total_return']['min'])} to "
            f"{ret(PAIRS['total_return']['max'])} on the same days",
        "in_short_copies":
            f"Counted from 2018, a version of the rules that knows nothing returns at least as "
            f"much as the rerun it is copied from {pct(OWN['total_return']['median'], 0)} of the "
            f"time. Counted from 2017, a year in which "
            f"{N - FROM_2017['bought_in_the_first_year']} of the {N} reruns never bought while "
            f"BTC rose {1 + year['buy_and_hold']:.0f}-fold, "
            f"{pct(long_copies['total_return']['median'], 0)} of the time",
        "prices_to": f"Prices are Yahoo Finance daily closes up to {day(d['last_day'])}.",
        "window_earlier": f"- **2018 to 2020** ({S['earlier']['days']:,} days).",
        "window_tuned":
            f"- **1 January 2021 to {day(d['freeze_date'])}** ({d['days_tuned']:,} days).",
        "window_since":
            f"- **Since the freeze**: the {d['days_since_freeze']} days from 19 March 2026 to "
            f"{day(d['last_day'])}.",
        "footnote_published":
            f"The figure shown carries the published calendar back: refits on "
            f"{day(S['earlier']['first_refit_on_the_published_calendar'])} and every 60 days from "
            f"there, which lands on 1 January 2021. Restarting the cycle on 1 January 2018 instead "
            f"gives {ret(EARLY['rules_cycle_restarted']['total_return'])}",
        "footnote_typical": f"² The middle value of {N} reruns",

        # 1. the headline
        "headline":
            f"gives {ret(tuned['total_return'])}, a Sharpe ratio (return per unit of risk) of "
            f"{tuned['sharpe']:.2f}, a worst drawdown of {pct(tuned['max_drawdown'])} and "
            f"{tuned['trades']} trades",
        "headline_hold":
            f"Buying and holding comes to {ret(HOLD['tuned']['total_return'])} with a Sharpe ratio "
            f"of {HOLD['tuned']['sharpe']:.2f} and a worst drawdown of "
            f"{pct(HOLD['tuned']['max_drawdown'])}",

        # 2. nearby settings
        "seed_range":
            f"yet the result moves between {ret(SEEDS['total_return']['min'])} and "
            f"{ret(SEEDS['total_return']['max'])}",
        "threshold_peak":
            f"all {GRID['neighbours']} neighbouring pairs return less, and of the {GRID['count']} "
            f"pairs tried only {GRID['total_return']['versus_published']['above']} return more and "
            + ("none has a higher Sharpe ratio" if GRID["sharpe"]["versus_published"]["above"] == 0
               else f"{GRID['sharpe']['versus_published']['above']} have a higher Sharpe ratio"),
        "prices_moved":
            f"A change of about {part_in(1e-5)}, which is half a dollar on a 50,000-dollar price, "
            f"moves the headline anywhere between {ret(NUDGES[1e-5]['total_return']['min'])} and "
            f"{ret(NUDGES[1e-5]['total_return']['max'])}",
        "probabilities":
            f"On 90% of days they lie between {p['percentile_5']:.2f} and {p['percentile_95']:.2f}, "
            f"and on {pct(p['share_between'], 0)} of days they lie between the two thresholds",
        "seed_moves":
            f"Another seed moves a day's probability by {p['median_change_with_another_seed']:.3f} "
            f"on a typical day, and that changes the position held on "
            f"{pct(SEEDS['days_position_differs']['median'])} of days",
        "trades_count":
            f"Of the {TRADES['count']} stays in BTC on the tuned days, {TRADES['winners']} made money.",
        "best_trade":
            f"The stay from {day(TRADES['best']['entry'])} to {day(TRADES['best']['exit'])} returned "
            f"{ret(TRADES['best']['return'])} and accounts for "
            f"{pct(TRADES['best_share_of_growth'], 0)} of all the growth; the best three account "
            f"for {pct(TRADES['best_three_share_of_growth'], 1)} of it; the other "
            f"{TRADES['count'] - 3} together lost {pct(abs(TRADES['all_but_best_three_return']))}.",

        # 3. forecasts
        "score_range":
            f"Across the {N} random reruns the ranking score runs from "
            f"{pct(PAIRS['auc_tuned']['min'])} to {pct(PAIRS['auc_tuned']['max'])} on the tuned days "
            f"and from {pct(PAIRS['earlier']['auc']['min'])} to {pct(PAIRS['earlier']['auc']['max'])} "
            f"in 2018 to 2020",
        "earlier_score_shifts":
            f"{earlier_shifted['at_least_as_good']} of the {earlier_shifted['shifts']:,} shifted "
            f"versions of its forecasts scored at least as well",
        "earlier_score_above":
            f"{PAIRS['earlier']['auc']['versus_top_of_shifted_range']['above']} of the {N} "
            f"reruns score above the top of the range shown",
        "score_longer":
            f"Counted from 2017 instead of 2018, the published seed's ranking score is "
            f"{pct(SKILL['longer']['auc'])}, which "
            f"{SKILL['longer_with_shifted_forecasts']['at_least_as_good']} of its "
            f"{SKILL['longer_with_shifted_forecasts']['shifts']:,} shifted versions match or beat",
        "later_scores":
            f"From 2021 on, tuned on or not, not one of the {N} reruns leaves the range"
            if PAIRS["auc_tuned"]["versus_top_of_shifted_range"]["above"]
            + PAIRS["auc_tuned"]["versus_bottom_of_shifted_range"]["below"]
            + PAIRS["auc_since"]["versus_top_of_shifted_range"]["above"]
            + PAIRS["auc_since"]["versus_bottom_of_shifted_range"]["below"] == 0
            else "From 2021 on, some reruns leave the range",
        "health":
            f"On prices to {day(HEALTH['last_day'])} its \"Model Health\" panel gives a "
            f"walk-forward accuracy of {pct(HEALTH['walk_forward_accuracy'])}, where always "
            f"answering \"up\" would have scored {pct(HEALTH['always_up_accuracy'])}; with up days "
            f"and down days counted equally the accuracy is "
            f"{pct(HEALTH['walk_forward_balanced_accuracy'])}, against 50% for guessing",
        "health_training": f"with the training accuracy ({pct(HEALTH['train_accuracy'])})",
        "health_latest":
            f"On prices to {day(HEALTH_NOW['last_day'])} the three figures are "
            f"{pct(HEALTH_NOW['walk_forward_accuracy'])}, {pct(HEALTH_NOW['always_up_accuracy'])} and "
            f"{pct(HEALTH_NOW['walk_forward_balanced_accuracy'])}",

        # 4. the typical rerun
        "days_in_btc":
            f"it holds BTC on {pct(PAIRS['earlier']['days_in_btc']['median'], 0)} of days in 2018 "
            f"to 2020 and {pct(PAIRS['days_in_btc']['median'], 0)} on the tuned days, where the "
            f"filter alone holds it on {pct(EARLY['trend_only']['days_in_btc'], 0)} and "
            f"{pct(TREND['tuned']['days_in_btc'], 0)}",
        "shifted_drawdown":
            f"{share(EARLY_SHIFTS['max_drawdown']['versus_trend_only']['above'], EARLY_SHIFTS['shifts'])} "
            f"of them in 2018 to 2020 and "
            f"{share(SHIFTS['max_drawdown']['versus_trend_only']['above'], SHIFTS['shifts'])} on the "
            f"tuned days",
        "shifted_return":
            f"the typical copy of the published run returned "
            f"{ret(EARLY_SHIFTS['total_return']['median'])} in 2018 to 2020, against "
            f"{ret(EARLY['trend_only']['total_return'])} for the filter alone",
        "copies_2018":
            f"the typical rerun is matched on return by {pct(OWN['total_return']['median'], 0)} of "
            f"them and on Sharpe ratio by {pct(OWN['sharpe']['median'], 0)}",
        "copies_2018_exposure":
            f"its copies hold BTC on {pct(OWN['days_in_btc']['median'], 0)} of days, the reruns on "
            f"{pct(PAIRS['earlier']['days_in_btc']['median'], 0)}",
        "copies_2018_drawdown":
            f"{pct(OWN['max_drawdown']['median'], 0)} of them have one as small",
        "copies_published_2018":
            f"{share(at_least(EARLY_SHIFTS['total_return']['versus_published']), EARLY_SHIFTS['shifts'])} "
            f"of its copies return as much and "
            f"{share(at_least(EARLY_SHIFTS['sharpe']['versus_published']), EARLY_SHIFTS['shifts'])} "
            f"have a Sharpe ratio as high",
        "none_bought":
            (f"{N - 1} of the {N} reruns do not hold BTC on a single day of 2017, while BTC "
             f"rises {100 * year['buy_and_hold']:,.0f}%. The other one bought on a probability "
             f"of {FROM_2017['highest_probability_in_the_first_year']['max']:.6f}, a hair over "
             f"the 0.51 threshold, and held for {FROM_2017['most_days_held_in_the_first_year']} days"
             if FROM_2017["bought_in_the_first_year"] == 1 else
             f"{N - FROM_2017['bought_in_the_first_year']} of the {N} reruns do not hold BTC on a "
             f"single day of 2017, while BTC rises {100 * year['buy_and_hold']:,.0f}%"),
        "longer_typical":
            f"Over 2017 to 2020 the typical rerun returns {ret(FROM_2017['total_return']['median'])}, "
            f"against {ret(long_rows['trend_only']['total_return'])} for the filter alone and "
            f"{ret(long_rows['buy_and_hold']['total_return'])} for buying and holding",
        "longer_sharpe":
            f"none of the {N} has a higher Sharpe ratio than the filter alone or than buying and "
            f"holding"
            if FROM_2017["sharpe"]["versus_trend_only"]["above"]
            + FROM_2017["sharpe"]["versus_buy_and_hold"]["above"] == 0 else
            f"{FROM_2017['sharpe']['versus_trend_only']['above']} of the {N} have a higher Sharpe "
            f"ratio than the filter alone and {FROM_2017['sharpe']['versus_buy_and_hold']['above']} "
            f"than buying and holding",
        "copies_2017":
            f"the typical rerun is matched on return by "
            f"{pct(long_copies['total_return']['median'], 0)} of its own copies and on Sharpe "
            f"ratio by {pct(long_copies['sharpe']['median'], 0)}",
        "copies_tuned":
            f"{share(at_least(SHIFTS['total_return']['versus_published']), SHIFTS['shifts'], 1)} "
            f"return as much, "
            f"{share(at_least(SHIFTS['sharpe']['versus_published']), SHIFTS['shifts'], 1)} have a "
            f"Sharpe ratio as high and "
            f"{share(at_least(SHIFTS['max_drawdown']['versus_published']), SHIFTS['shifts'], 1)} a "
            f"drawdown as small",

        # 5. the published version away from the tuned days
        "untuned_earlier":
            f"- **2018 to 2020.** With the published refit calendar carried back, the published "
            f"seed returns {ret(EARLY['rules']['total_return'])}, ahead of the filter alone "
            f"({ret(EARLY['trend_only']['total_return'])}) and of buying and holding "
            f"({ret(EARLY['buy_and_hold']['total_return'])}). With the cycle restarted on 1 January "
            f"2018 it returns {ret(EARLY['rules_cycle_restarted']['total_return'])}, behind both. "
            f"Over all {PHASES['earlier']['count']} start days it runs from {ret(start_days['min'])} "
            f"to {ret(start_days['max'])}, with {ret(start_days['median'])} in the middle; "
            f"{start_days['versus_trend_only']['above']} of the {PHASES['earlier']['count']} beat "
            f"the filter.",
        "untuned_since":
            f"- **Since the freeze.** {ret(since['total_return'])}, against "
            f"{ret(TREND['since_freeze']['total_return'])} for the filter alone and "
            f"{ret(ROWS['cash']['since_freeze']['total_return'])} for cash, while BTC fell "
            f"{pct(abs(HOLD['since_freeze']['total_return']))}. The whole gap to the filter comes "
            f"from one sale: on {day(sale['day'])} the probability was {sale['probability']:.4f}, "
            f"just under the 0.46 threshold, the rules sold, and BTC rose "
            f"{pct(AGAINST['btc_return_from_first_to_last'])} over the "
            f"{AGAINST['days_held_differently']} days they were out. "
            f"{PAIRS['since_freeze']['versus_published']['above']} of the {N} random reruns "
            f"did better, and {PAIRS['since_freeze']['versus_trend_only']['level']} of them ended "
            f"exactly where the filter alone did",
        "links":
            f"the rank correlation between its return on the tuned days and its return in 2018 to "
            f"2020 is {signed(links['earlier'])}, and with its return since the freeze "
            f"{signed(links['since_freeze'])}",
        "few_trades":
            f"The {d['days_since_freeze']} days since the freeze hold only {since['trades']} trades",

        # 6. smaller points
        "cash":
            f"With cash earning nothing the published run returns {ret(cash_free['total_return'])} "
            f"instead of {ret(tuned['total_return'])}",
        "cash_counts":
            f"{early_no_cash['versus_buy_and_hold']['above']} of the {N} random reruns then beat "
            f"buying and holding in 2018 to 2020 instead of "
            f"{PAIRS['earlier']['total_return']['versus_buy_and_hold']['above']}, and "
            f"{no_cash['versus_buy_and_hold']['above']} instead of "
            f"{PAIRS['total_return']['versus_buy_and_hold']['above']} on the tuned days. Against "
            f"the filter alone, which sits in cash too, the counts are "
            f"{early_no_cash['versus_trend_only']['above']} and "
            f"{no_cash['versus_trend_only']['above']} instead of "
            f"{PAIRS['earlier']['total_return']['versus_trend_only']['above']} and "
            f"{PAIRS['total_return']['versus_trend_only']['above']}",
        "cash_typical":
            f"The typical rerun then returns "
            f"{ret(early_no_cash['median'])} in 2018 to 2020, against "
            f"{ret(EARLY['trend_only_if_cash_earned_nothing']['total_return'])} for the filter "
            f"alone and {ret(EARLY['buy_and_hold']['total_return'])} for buying and holding, and "
            f"{ret(no_cash['median'])} on the tuned days, against "
            f"{ret(ROWS['trend_only_if_cash_earned_nothing']['tuned']['total_return'])} and "
            f"{ret(HOLD['tuned']['total_return'])}",
        "sharpe_over_cash":
            f"Measured over that 4%, they are {tuned['sharpe_over_cash']:.2f} for the rules and "
            f"{HOLD['tuned']['sharpe_over_cash']:.2f} for buying and holding",
        "daily":
            f"Refitted daily, the backtest gives {ret(daily['tuned']['total_return'])} on the tuned "
            f"days and {ret(daily['since_freeze']['total_return'])} since the freeze",
        "peak_2017":
            f"In 2017 the published seed's probability stays below 0.51 on all {year['days']} "
            f"days (it peaks at {year['highest_probability']:.3f})",
        "late_models":
            f"the models refitted from {day(late[0]['day'])} on had {late[0]['training_rows']} to "
            f"{late[-1]['training_rows']} days (the first model of 2018 had "
            f"{S['earlier']['first_training_rows']})",
        "btc_close":
            f"BTC closed at {d['btc_close']['test_start']:,.0f} dollars on 1 January 2021, "
            f"{d['btc_close']['freeze_date']:,.0f} on {day(d['freeze_date'])} and "
            f"{d['btc_close']['last_day']:,.0f} on {day(d['last_day'])}",

        # the table of claims that do not hold up
        "gap_points":
            f"The published run is {100 * (tuned['total_return'] - HOLD['tuned']['total_return']):.1f} "
            f"points ahead on the completed day. The middle one of the {N} random reruns "
            f"returns {ret(PAIRS['total_return']['median'])}, "
            f"{abs(100 * (PAIRS['total_return']['median'] - HOLD['tuned']['total_return'])):.1f} points "
            + ("behind" if PAIRS["total_return"]["median"] < HOLD["tuned"]["total_return"]
               else "ahead of") + " buying and holding.",
        "said_up":
            f"With these weights the model says \"up\" on {pct(SKILL['tuned']['said_up_share'], 0)} "
            f"of the tuned days, although BTC was higher ten days later on "
            f"{pct(SKILL['tuned']['up_share'], 0)} of them.",
        "typical_sharpe":
            f"A typical rerun also has a higher Sharpe ratio than buying and holding "
            f"({PAIRS['sharpe']['versus_buy_and_hold']['above']} of {N} on the tuned days, "
            f"{PAIRS['earlier']['sharpe']['versus_buy_and_hold']['above']} of {N} in 2018 to 2020), "
            f"from holding BTC about half as often; counted from 2017, "
            + ("none does" if FROM_2017["sharpe"]["versus_buy_and_hold"]["above"] == 0
               else f"{FROM_2017['sharpe']['versus_buy_and_hold']['above']} of {N} do"),
        "training_periods":
            f"Moving the day the refitting cycle starts moves the result from "
            f"{ret(PHASES['total_return']['min'])} to {ret(PHASES['total_return']['max'])}",
    }


def mismatch_rows():
    tuned = RULES["tuned"]
    return [
        f"| The results table: +215% against +144%, Sharpe 1.03 against 0.58, max drawdown −22% "
        f"against −77%, 46 trades | Reproduced: {ret(tuned['total_return'])} against "
        f"{ret(HOLD['tuned']['total_return'])}, {tuned['sharpe']:.2f} against "
        f"{HOLD['tuned']['sharpe']:.2f}, {pct(tuned['max_drawdown'])} against "
        f"{pct(HOLD['tuned']['max_drawdown'])}, {tuned['trades']} trades.",
        f"| The model health table: training 55.5%, walk-forward 46.2%, gap 9.4%, \"Robust\" | "
        f"Those are the figures of the settings one commit earlier; the table was not updated "
        f"after the last change. With the published settings the same check gives "
        f"{pct(HEALTH['train_accuracy'])}, {pct(HEALTH['walk_forward_accuracy'])} and a gap of "
        f"{100 * HEALTH['gap']:.1f} points.",
    ]


@pytest.mark.parametrize("row", main_table() + choices_table() + skill_table() + typical_table()
                         + mismatch_rows())
def test_table_rows_are_built_from_the_results(row):
    assert row in README, row


@pytest.mark.parametrize("sentence", list(sentences().values()), ids=list(sentences()))
def test_sentences_are_built_from_the_results(sentence):
    assert sentence in README, sentence


def test_the_formatting_helpers():
    assert pct(0.1234) == "12.3%" and pct(-0.1234) == "−12.3%" and pct(0.1234, sign=True) == "+12.3%"
    assert pct(0.0) == "0.0%" and pct(-0.0004) == "0.0%" and pct(0.4696, 0) == "47%"
    assert ret(2.1522) == "+215.2%" and ret(-0.0721) == "−7.2%" and ret(26.51) == "+2,651.0%"
    assert signed(-0.114) == "−0.11" and signed(0.031) == "+0.03"
    assert day("2023-10-23") == "23 October 2023" and day("2026-03-18") == "18 March 2026"
    assert at_least({"above": 3, "level": 1, "below": 9}) == 4
    assert share(1, 8) == "12%" and share(1, 8, 1) == "12.5%"
    assert part_in(1e-5) == "one part in 100,000" and part_in(1e-10) == "one part in ten billion"


def test_what_is_written_out_by_hand_still_holds():
    """The statements in the README's prose that are not rebuilt above."""
    tuned, since = RULES["tuned"], RULES["since_freeze"]
    assert ret(tuned["total_return"]) == "+215.2%" and f"{tuned['sharpe']:.2f}" == "1.03"
    assert pct(tuned["max_drawdown"]) == "−22.3%" and tuned["trades"] == 46
    assert S["data"]["freeze_date"] == "2026-03-18" and S["data"]["test_start"] == "2021-01-01"
    assert (S["earlier"]["first_day"], S["earlier"]["last_day"]) == ("2018-01-01", "2020-12-31")
    assert N == 200 and SEEDS["count"] == 100 and PHASES["count"] == PHASES["earlier"]["count"] == 60

    # "it sits near the top of a wide spread": whichever choice is varied, few reruns return more
    # than the published run, and the reruns lie more than 100 percentage points apart
    for runs, count in ((SEEDS, SEEDS["count"]), (PHASES, PHASES["count"]), (PAIRS, N)):
        returns = runs["total_return"]
        assert returns["versus_published"]["above"] <= 0.15 * count
        assert returns["min"] < tuned["total_return"] < returns["max"]
        assert returns["max"] - returns["min"] > 1

    # "all eight neighbouring pairs return less"; "a change of one part in ten billion does nothing"
    assert GRID["neighbours_total_return"]["versus_published"]["below"] == GRID["neighbours"] == 8
    assert NUDGES[1e-10]["runs_with_a_different_position"] == 0
    assert NUDGES[1e-10]["largest_probability_change"] == 0.0
    assert NUDGES[1e-5]["runs_with_a_different_position"] > 0
    assert sorted(NUDGES) == [1e-10, 1e-5, 1e-4]

    # "the old rule would still print Robust"
    assert HEALTH["old_label"] == "Robust" and HEALTH_NOW["old_label"] == "Robust"

    # "a typical rerun earns about what the plain filter earns": within a fifth of it in both
    # long windows, and level with it since the freeze
    for window, filter_return in ((PAIRS, TREND["tuned"]["total_return"]),
                                  (PAIRS["earlier"], EARLY["trend_only"]["total_return"])):
        assert abs(window["total_return"]["median"] / filter_return - 1) < 0.2
    assert PAIRS["since_freeze"]["median"] == pytest.approx(TREND["since_freeze"]["total_return"])
    # "while holding BTC about half as often"
    assert 0.35 < PAIRS["days_in_btc"]["median"] / TREND["tuned"]["days_in_btc"] < 0.65
    assert 0.35 < PAIRS["earlier"]["days_in_btc"]["median"] / EARLY["trend_only"]["days_in_btc"] < 0.65
    # "against simply holding BTC it is level only because idle cash is assumed to earn 4%"
    for window, hold, no_cash_filter in (
            (PAIRS, HOLD["tuned"]["total_return"],
             ROWS["trend_only_if_cash_earned_nothing"]["tuned"]["total_return"]),
            (PAIRS["earlier"], EARLY["buy_and_hold"]["total_return"],
             EARLY["trend_only_if_cash_earned_nothing"]["total_return"])):
        assert abs(window["total_return"]["median"] / hold - 1) < 0.05          # level at 4%
        assert window["total_return_no_cash"]["median"] < 0.9 * hold            # behind at 0%
        assert abs(window["total_return_no_cash"]["median"] / no_cash_filter - 1) < 0.2
    # "every rerun had a smaller worst drawdown than the filter alone"
    assert PAIRS["max_drawdown"]["versus_trend_only"]["above"] == N
    assert PAIRS["earlier"]["max_drawdown"]["versus_trend_only"]["above"] == N
    # "counted from 2018 ... weak": a rerun is matched by its own copies fairly seldom
    assert 0.10 < OWN["total_return"]["median"] < 0.30 and 0.10 < OWN["sharpe"]["median"] < 0.30
    assert OWN["max_drawdown"]["median"] > 0.4                    # "no better than its copies'"
    assert abs(OWN["days_in_btc"]["median"] - PAIRS["earlier"]["days_in_btc"]["median"]) < 0.05
    # "the published seed on the carried-back calendar does a little better than that"
    for key in ("total_return", "sharpe"):
        matched = at_least(EARLY_SHIFTS[key]["versus_published"]) / EARLY_SHIFTS["shifts"]
        assert matched < OWN[key]["median"], key
    # "counted from 2017, it is gone": no rerun bought in 2017, none beats the filter or
    # buying and holding, and a copy that knows nothing does as well about half the time or more
    assert FROM_2017["bought_in_the_first_year"] <= 5 and FROM_2017["count"] == N
    assert FROM_2017["total_return"]["versus_trend_only"]["above"] == 0
    assert FROM_2017["total_return"]["versus_buy_and_hold"]["above"] == 0
    assert FROM_2017["own_copies"]["total_return"]["median"] > 0.4
    assert FROM_2017["own_copies"]["sharpe"]["median"] > 0.4
    assert LONGER["first_year"]["days_in_btc"] == 0 and LONGER["first_year"]["highest_probability"] < 0.51
    assert LONGER["first_day"] == "2017-01-01" and len(LONGER["first_year"]["refits"]) >= 3
    # "on the tuned days the published run beats nearly all of its own copies"
    for key in ("total_return", "sharpe", "max_drawdown"):
        assert at_least(SHIFTS[key]["versus_published"]) / SHIFTS["shifts"] < 0.12, key

    # section 5: ahead of both with the calendar carried back, behind both with the cycle restarted
    carried, restarted = EARLY["rules"]["total_return"], EARLY["rules_cycle_restarted"]["total_return"]
    both = (EARLY["trend_only"]["total_return"], EARLY["buy_and_hold"]["total_return"])
    assert carried > max(both) and restarted < min(both)
    assert S["earlier"]["carried_back_phase"] == 16
    # since the freeze: one stretch out of BTC while the filter was in, begun by a sale the
    # model made a hair under its threshold
    assert AGAINST["stretches"] == 1 and AGAINST["held_by_the_rules"] == "cash"
    sale = next(s for s in AGAINST["switches"] if s["day"] == AGAINST["first_day"])
    assert sale["to"] == "cash" and sale["above_average"] and 0.455 < sale["probability"] < 0.46
    assert since["total_return"] < TREND["since_freeze"]["total_return"]
    # "doing well on the tuned days does not carry over"
    for link in PAIRS["rank_correlation_with_tuned_return"].values():
        assert abs(link) < 0.2

    # section 3: every published score lies inside what shifted forecasts reach
    for key in ("tuned", "earlier", "since_freeze", "longer"):
        shifted = SKILL[f"{key}_with_shifted_forecasts"]
        assert shifted["low"] < SKILL[key]["auc"] < shifted["high"]
        assert 0.47 < SKILL[key]["balanced_accuracy"] < 0.55
    # "2018 to 2020 is the model's best stretch"
    assert SKILL["earlier"]["auc"] > max(SKILL["tuned"]["auc"], SKILL["since_freeze"]["auc"],
                                         SKILL["longer"]["auc"])


QUOTED = [
    "demonstrates a significant risk-adjusted return advantage",
    "The strategy outperforms passive Buy & Hold by +71 percentage points",
    "strictly preventing look-ahead bias",
    "Tuned for robustness",
    "to penalize the model heavily for missing Sell signals",
    "mirroring the live system's behavior",
    "demonstrates the strategy's robustness across different training periods",
    'The algorithm successfully acts as a "Crypto Regime Detector."',
]


def test_the_march_write_up_is_quoted_word_for_word():
    """Every phrase the table of claims puts in italics must stand in the write-up kept below it."""
    start = README.index("## Where the original write-up does not hold up")
    end = README.index("## The original write-up (March 2026)")
    table, write_up = README[start:end], README[end:]
    italic = re.findall(r"^\| \*(.+?)\* \|", table, flags=re.MULTILINE)
    # the last one quotes the list of tools as it read before it was corrected below
    assert italic[-1] == "Large Language Models (Gemini)"
    assert italic[:-1] == QUOTED
    for phrase in QUOTED:
        assert write_up.count(phrase) == 1, phrase
    # and the figures the table attributes to the old tables are the ones printed there
    for cell in ("| Total Return | +215% | +144% |", "| Max Drawdown | -22% | -77% |",
                 "| Sharpe Ratio | 1.03 | 0.58 |", "| Total Trades | 46 | N/A |",
                 "| Training Accuracy | 55.5% |", "| Walk-Forward CV | 46.2% |", "| Gap | 9.4% |",
                 "| Status | Robust |"):
        assert write_up.count(cell) == 1, cell
