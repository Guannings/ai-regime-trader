"""
A made-up market for the tests. Nothing is downloaded.

The prices are random walks whose drift changes every few months, so that the
series spends time above and below its 200-day average and the rules trade.
They mean nothing; the tests check the code's arithmetic, not the market.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import regime  # noqa: E402

FREEZE = "2023-01-31"       # the tests' stand-in for the real freeze date


def made_up_prices(seed=5, first="2014-09-17", last="2023-12-31"):
    """(BTC frame for every day, VIX frame for weekdays), each with Close and Volume."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(first, last, freq="D")
    drift = np.repeat(rng.choice([-0.004, 0.0005, 0.005], size=len(days) // 75 + 1), 75)[:len(days)]
    close = 300 * np.exp(np.cumsum(drift + 0.03 * rng.standard_normal(len(days))))
    volume = np.round(np.exp(rng.normal(23, 0.4, len(days))))
    btc = pd.DataFrame({"Close": close, "Volume": volume}, index=days)

    weekdays = pd.bdate_range(first, last)
    level = np.empty(len(weekdays))
    level[0] = 20.0
    shocks = rng.standard_normal(len(weekdays))
    for k in range(1, len(weekdays)):
        level[k] = max(9.0, level[k - 1] + 0.05 * (20 - level[k - 1]) + 1.2 * shocks[k])
    vix = pd.DataFrame({"Close": level, "Volume": 0.0}, index=weekdays)
    # Like the real index, the made-up one is closed on some weekdays: New Year's Day,
    # Christmas Day and a few others. BTC trades on those days and has to carry the
    # last VIX forward, and 1 January 2015, with nothing before it, has to drop out.
    closed = ((vix.index.month == 1) & (vix.index.day == 1)) \
        | ((vix.index.month == 12) & (vix.index.day == 25)) | (np.arange(len(vix)) % 61 == 60)
    return btc, vix[~closed]


@pytest.fixture(scope="session")
def market():
    return made_up_prices()


@pytest.fixture(scope="session")
def data(market):
    return regime.prepare(*market)


@pytest.fixture(scope="session")
def walk(data):
    """(test rows, probabilities, refits) of the published walk-forward."""
    return regime.walk_forward(data)


@pytest.fixture(scope="session")
def ran(walk):
    """(curve, positions) of the published rules."""
    test, probs, _ = walk
    return regime.run_rules(test, probs)


def toy(prices, averages):
    """A test window written out by hand: one row per day."""
    index = pd.date_range("2022-01-01", periods=len(prices), freq="D")
    return pd.DataFrame({"BTC": np.array(prices, dtype=float),
                         "SMA_200": np.array(averages, dtype=float)}, index=index)
