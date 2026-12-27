"""
The dashboard script against the module.

DL.01.3.7.2.1.py still carries the backtest's rules written out as they were
published. These tests run the script itself on the made-up market (Yahoo and
Streamlit are replaced) and check that its forecasts, positions, money and
live signal are exactly what regime.py computes. If the rules were changed in
one place and not the other, this fails.
"""

import runpy
import sys

import numpy as np
import pandas as pd
import pytest

import regime
from conftest import ROOT, made_up_prices

DASHBOARD = ROOT / "DL.01.3.7.2.1.py"

# one made-up market for each thing the live panel can say: how it must look
SIGNALS = {
    5: ("BLOCKED (Bear Regime)", "orange", "0% (Safety First)", "warning"),
    0: ("SELL / CASH", "red", "0% (Cash Yield)", "error"),
    9: ("NEUTRAL / HOLD", "gray", "Unchanged", "info"),
    2: ("BUY / LONG BTC", "green", "100% (1x BTC)", "success"),
    19: ("BLOCKED (Bear Regime)", "orange", "0% (Safety First)", "warning"),   # see below
}


class Blank:
    """Stands in for Streamlit: accepts any call, shows nothing."""

    def __getattr__(self, name):
        return Blank()

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs and not isinstance(args[0], Blank):
            return args[0]                      # used as a decorator
        return Blank()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter([Blank(), Blank(), Blank()])


def as_yahoo_sends_it(btc, vix):
    """Frames with time zones and extra columns, as yfinance returns them."""
    frames = {}
    for ticker, frame, zone in (("BTC-USD", btc, "UTC"), ("^VIX", vix, "America/Chicago")):
        frame = frame.copy()
        frame.index = frame.index.tz_localize(zone)
        frame["Open"] = frame["Close"]
        frames[ticker] = frame
    return frames


def patch_yahoo(monkeypatch, btc, vix):
    import yfinance
    frames = as_yahoo_sends_it(btc, vix)

    class Ticker:
        def __init__(self, ticker):
            self.ticker = ticker

        def history(self, period="max"):
            assert period == "max"
            return frames[self.ticker].copy()

    monkeypatch.setattr(yfinance, "Ticker", Ticker)


def run_dashboard(monkeypatch, btc, vix):
    patch_yahoo(monkeypatch, btc, vix)
    monkeypatch.setitem(sys.modules, "streamlit", Blank())
    return runpy.run_path(str(DASHBOARD), run_name="__main__")


def compare_with_the_module(page, btc, vix):
    """Everything the page computed against regime.py; returns the module's pieces."""
    data = regime.prepare(btc, vix)
    test, probs, _ = regime.walk_forward(data)
    curve, positions = regime.run_rules(test, probs)
    assert list(page["dates"]) == list(test.index)
    assert np.array_equal(page["probs"], probs)
    assert np.array_equal(np.array(page["signals"]), positions)
    assert np.array_equal(np.array(page["portfolio"]), curve.values)
    assert np.array(page["buy_hold"]) == pytest.approx(regime.buy_and_hold(test).values, rel=1e-12)

    signal, _ = regime.latest_signal(data)
    assert page["signal"] == signal["signal"]
    assert page["latest_prob"] == signal["probability"]
    assert page["latest_date"] == signal["date"]
    assert page["latest_price"] == signal["price"]

    health = regime.health_check(data)
    assert page["train_score"] == health["train_accuracy"]
    assert page["avg_cv_score"] == pytest.approx(health["walk_forward_accuracy"], abs=1e-15)
    assert page["always_up_score"] == pytest.approx(health["always_up_accuracy"], abs=1e-15)
    assert page["balanced_score"] == pytest.approx(health["walk_forward_balanced_accuracy"], abs=1e-15)

    # the report grades the positions the backtest held, on the days that have an outcome
    held, outcome = positions[:-10], test["Target"].values[:-10].astype(int)
    assert page["report"]["accuracy"] == pytest.approx(np.mean(held == outcome))
    assert page["report"]["1"]["support"] == outcome.sum()
    assert page["report"]["0"]["support"] == len(outcome) - outcome.sum()

    # the chart: the blue line is the strategy, the dashed one is buy-and-hold
    blue, dashed = page["ax1"].get_lines()
    assert blue.get_label() == "Active AI (BTC) [Net of Fees]"
    assert dashed.get_label() == "Passive BTC Buy & Hold"
    assert np.array_equal(blue.get_ydata(), curve.values)
    assert np.allclose(dashed.get_ydata(), regime.buy_and_hold(test).values)
    assert not np.allclose(blue.get_ydata(), dashed.get_ydata())
    return data, test, probs, signal


@pytest.mark.parametrize("seed", list(SIGNALS))
def test_the_dashboard_computes_what_the_module_computes(monkeypatch, seed):
    btc, vix = made_up_prices(seed)
    page = run_dashboard(monkeypatch, btc, vix)
    data, test, probs, signal = compare_with_the_module(page, btc, vix)
    expected_signal, colour, exposure, _ = SIGNALS[seed]
    assert signal["signal"] == expected_signal and signal["date"] == "2023-12-31"
    assert (page["color_code"], page["exposure"]) == (colour, exposure)
    if seed == 19:
        # below its average with a probability between the thresholds: the backtest holds
        # cash here, and until December 2026 the page said "hold the current position"
        assert 0.46 <= signal["probability"] <= 0.51 and not signal["above_trend"]


def test_the_dashboard_agrees_with_the_module_when_the_model_has_too_little_history(monkeypatch):
    # prices that only start in mid-2020: the first refits have no 200 days to train on,
    # and until they do the forecast is one half
    btc, vix = made_up_prices(first="2020-06-01")
    page = run_dashboard(monkeypatch, btc, vix)
    data, test, probs, _ = compare_with_the_module(page, btc, vix)
    assert test.index[0] == pd.Timestamp("2021-01-01")
    waiting = int((probs == 0.5).sum())
    assert waiting >= 300 and (probs[:waiting] == 0.5).all() and (probs[waiting:] != 0.5).all()


def test_the_dashboard_leaves_out_todays_unfinished_bar(monkeypatch):
    btc, vix = made_up_prices()
    monkeypatch.setattr(regime, "utc_today", lambda: pd.Timestamp("2023-12-31"))
    page = run_dashboard(monkeypatch, btc, vix)
    assert page["latest_date"] == "2023-12-30"
    assert page["data_for_prediction"].index[-1] == pd.Timestamp("2023-12-30")

    yesterday = regime.prepare(btc[btc.index < "2023-12-31"], vix[vix.index < "2023-12-31"])
    signal, _ = regime.latest_signal(yesterday)
    assert page["latest_prob"] == signal["probability"]
    assert page["latest_price"] == signal["price"] == btc["Close"].loc["2023-12-30"]
    test, probs, _ = regime.walk_forward(yesterday)
    assert np.array_equal(page["probs"], probs)


@pytest.mark.parametrize("seed", [5, 0, 9, 2])
def test_the_dashboard_runs_under_streamlit_and_shows_the_modules_numbers(monkeypatch, seed):
    streamlit = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    btc, vix = made_up_prices(seed)
    patch_yahoo(monkeypatch, btc, vix)
    streamlit.cache_data.clear()
    page = AppTest.from_file(str(DASHBOARD), default_timeout=300).run()
    streamlit.cache_data.clear()
    assert not page.exception, [e.value for e in page.exception]

    data = regime.prepare(btc, vix)
    signal, _ = regime.latest_signal(data)
    health = regime.health_check(data)
    shown = {m.label: m.value for m in page.metric}
    assert shown == {
        "Latest Date": "2023-12-31",
        "BTC Price": f"${signal['price']:,.2f}",
        "AI Confidence": f"{signal['probability'] * 100:.1f}%",
        "Training Accuracy": f"{health['train_accuracy'] * 100:.1f}%",
        "Walk-Forward Score": f"{health['walk_forward_accuracy'] * 100:.1f}%",
        'Always answering "up"': f"{health['always_up_accuracy'] * 100:.1f}%",
        "Balanced Walk-Forward Score": f"{health['walk_forward_balanced_accuracy'] * 100:.1f}%",
    }

    # the signal is shown in the box of its own colour, and nowhere else
    expected_signal, _, _, box = SIGNALS[seed]
    assert signal["signal"] == expected_signal
    headline = f"### SIGNAL: {expected_signal}"
    boxes = {"success": page.success, "error": page.error, "warning": page.warning, "info": page.info}
    for name, elements in boxes.items():
        found = [element.value for element in elements if element.value == headline]
        assert len(found) == (1 if name == box else 0), (name, [e.value for e in elements])
    words = " ".join(str(element.value) for element in page.markdown)
    if expected_signal == "BUY / LONG BTC":
        assert "BTC allocation authorized" in words and "100% (1x BTC)" in words
    else:
        assert "BTC allocation authorized" not in words
    if expected_signal == "NEUTRAL / HOLD":
        assert "(46-51%)" in words

    notices = [element.value for element in page.info if "Checked in December 2026" in element.value]
    assert len(notices) == 1
    assert "19 March 2026" in notices[0] and "github.com/Guannings/ai-regime-trader" in notices[0]
    everything = words + page.title[0].value + " ".join(c.value for c in page.sidebar.caption)
    assert "Institutional" not in everything
    # no verdict is printed in the health panel any more, only numbers and what they mean
    assert not page.sidebar.warning and not page.sidebar.success and not page.sidebar.error
    explained = [c.value for c in page.sidebar.caption if "guessing scores 50%" in c.value]
    assert len(explained) == 1


def test_the_rules_written_in_the_dashboard_are_the_published_ones():
    """A plain reading of the file: the numbers that define the rules, as frozen in March 2026."""
    text = DASHBOARD.read_text(encoding="utf-8")
    for line in [
        'TRAIN_START = "2015-01-01"',
        "RISK_FREE_RATE = 0.04",
        "TRANSACTION_COST = 0.001  # 0.1% per trade (crypto exchange fees)",
        "future_returns = data['BTC'].shift(-10) / data['BTC'] - 1",
        "data['Target'] = (future_returns > 0.0).astype(int)",
        'TEST_START_DATE = "2021-01-01"',
        "feature_cols = ['Dist_SMA200', 'SMA_Cross', 'VIX_Norm', 'VIX_Change', 'Vol_20', 'RSI', "
        "'Volume_Ratio', 'Mom_20']",
        "    n_estimators=60, max_depth=1, learning_rate=0.03,",
        "    subsample=0.5, min_samples_leaf=120, random_state=42",
        "    RETRAIN_INTERVAL = 60  # Retrain every 60 days",
        "            train_cutoff = dates[i] - relativedelta(months=6)",
        "            if len(bt_train) >= 200:",
        "            probs[i] = 0.5",
        "        is_bull_regime = btc_vals[i - 1] > sma_vals[i - 1]",
        "        elif prob > 0.51:  # Only Buy if Regime is Bull AND AI is Confident",
        "        elif prob < 0.46:  # Sell if AI gets scared",
        "    daily_cash_yield = RISK_FREE_RATE / 365",
        "if latest_prob > 0.51 and is_bull_regime:",
        "elif latest_prob < 0.46:",
        "TRAIN_CUTOFF = data.index[-1] - relativedelta(months=6)",
        "data = data.ffill().dropna()",
    ]:
        assert text.count(line) == 1, line
    for gone in ("(45-55%)", "Institutional-Grade", "st.sidebar.success", "Trade blocked for safety"):
        assert gone not in text, gone
