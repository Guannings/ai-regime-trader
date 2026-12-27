"""The eight features and the label, checked by hand on the made-up market."""

import numpy as np
import pandas as pd
import pytest

import regime
from conftest import made_up_prices


@pytest.fixture(scope="module")
def joined(market):
    """BTC days from 2015 on with the VIX carried over weekends, as prepare() starts."""
    btc, vix = market
    frame = pd.DataFrame({"BTC": btc["Close"], "Volume": btc["Volume"], "VIX": vix["Close"]})
    return frame[frame.index >= "2015-01-01"].ffill().dropna()


def test_columns_rows_and_no_gaps(data, joined):
    assert list(data.columns) == ['BTC', 'BTC_Volume', 'VIX', 'SMA_200', 'SMA_50', 'Dist_SMA200',
                                  'SMA_Cross', 'VIX_Norm', 'VIX_Change', 'Vol_20', 'RSI',
                                  'Vol_SMA20', 'Volume_Ratio', 'Mom_20', 'Target']
    assert regime.FEATURES == ['Dist_SMA200', 'SMA_Cross', 'VIX_Norm', 'VIX_Change', 'Vol_20',
                               'RSI', 'Volume_Ratio', 'Mom_20']
    # the 200-day average needs 200 days, so the first row is the 200th day. The count
    # starts on 2 January 2015: the VIX is closed on New Year's Day and there is nothing
    # earlier to carry forward, so that day drops out (it must not be filled from later).
    assert data.index[0] == joined.index[199] == pd.Timestamp("2015-07-20")
    assert joined.index[0] == pd.Timestamp("2015-01-02")
    assert data.index[-1] == joined.index[-1]
    assert not data[regime.FEATURES].isna().any().any()
    assert (data.index[1:] - data.index[:-1] == pd.Timedelta(days=1)).all()


def test_prices_before_2015_are_not_used(market, data):
    btc, vix = market
    assert btc.index[0] < pd.Timestamp("2015-01-01")
    later = regime.prepare(btc[btc.index >= "2015-01-01"], vix)
    pd.testing.assert_frame_equal(later, data)


def test_trend_features_by_hand(data, joined):
    day = data.index[700]
    k = joined.index.get_loc(day)
    close = joined["BTC"].values
    sma200 = close[k - 199:k + 1].mean()
    sma50 = close[k - 49:k + 1].mean()
    row = data.loc[day]
    assert row["BTC"] == close[k]
    assert row["SMA_200"] == pytest.approx(sma200, rel=1e-12)
    assert row["SMA_50"] == pytest.approx(sma50, rel=1e-12)
    assert row["Dist_SMA200"] == pytest.approx((close[k] - sma200) / sma200, rel=1e-10)
    assert row["SMA_Cross"] == pytest.approx(sma50 / sma200 - 1, rel=1e-10)
    assert row["Mom_20"] == pytest.approx(close[k] / close[k - 20] - 1, rel=1e-10)


def test_vix_is_carried_over_a_closed_weekday(market, data):
    btc, vix = market
    assert pd.Timestamp("2015-01-01") not in vix.index and pd.Timestamp("2015-01-01") in btc.index
    christmas = pd.Timestamp("2019-12-25")                  # a Wednesday; the index is closed
    assert christmas not in vix.index and christmas.day_name() == "Wednesday"
    assert data.loc[christmas, "VIX"] == vix.loc["2019-12-24", "Close"]
    assert data.loc[christmas, "VIX"] != vix.loc["2019-12-26", "Close"]


def test_vix_is_carried_over_the_weekend(market, data):
    _, vix = market
    saturday = next(d for d in data.index[300:]
                    if d.day_name() == "Saturday" and d - pd.Timedelta(days=1) in vix.index)
    friday = saturday - pd.Timedelta(days=1)
    assert data.loc[saturday, "VIX"] == vix.loc[friday, "Close"]
    assert data.loc[saturday + pd.Timedelta(days=1), "VIX"] == vix.loc[friday, "Close"]
    assert data.loc[saturday, "VIX_Norm"] == pytest.approx(vix.loc[friday, "Close"] / 100)
    # the five-day change counts calendar days, because BTC trades every day
    five_back = data["VIX"].shift(5).loc[saturday]
    assert data.loc[saturday, "VIX_Change"] == pytest.approx(data.loc[saturday, "VIX"] / five_back - 1)
    assert five_back == joined_vix(market).loc[saturday - pd.Timedelta(days=5)]


def joined_vix(market):
    btc, vix = market
    return vix["Close"].reindex(btc.index).ffill()


def test_volatility_volume_and_rsi_by_hand(data, joined):
    day = data.index[900]
    k = joined.index.get_loc(day)
    close, volume = joined["BTC"].values, joined["Volume"].values
    daily = close[1:] / close[:-1] - 1          # daily[j] is the return of day j + 1
    last20 = daily[k - 20:k]
    assert data.loc[day, "Vol_20"] == pytest.approx(last20.std(ddof=1), rel=1e-10)
    assert data.loc[day, "Volume_Ratio"] == pytest.approx(volume[k] / volume[k - 19:k + 1].mean(),
                                                         rel=1e-10)
    last14 = daily[k - 14:k]
    gains, losses = last14[last14 > 0].sum(), abs(last14[last14 < 0].sum())
    assert losses > 0
    assert data.loc[day, "RSI"] == pytest.approx(100 - 100 / (1 + gains / losses), rel=1e-10)
    assert 0 < data.loc[day, "RSI"] < 100


def test_rsi_is_50_when_fourteen_days_had_no_loss():
    """The script's own rule: with nothing lost, the gain-to-loss ratio is set to 1."""
    btc, vix = made_up_prices(seed=3)
    btc = btc.copy()
    # one day down 3%, then twenty days up 1% each
    btc.loc[btc.index[-21], "Close"] = btc["Close"].iloc[-22] * 0.97
    btc.loc[btc.index[-20:], "Close"] = btc["Close"].iloc[-21] * 1.01 ** np.arange(1, 21)
    prepared = regime.prepare(btc, vix)
    assert prepared["RSI"].iloc[-1] == pytest.approx(50.0)
    assert prepared["RSI"].iloc[-7] == pytest.approx(50.0)
    # eight days back, the fourteen-day window still holds the down day
    assert prepared["RSI"].iloc[-8] == pytest.approx(100 - 100 / (1 + 13 * 0.01 / 0.03))


def test_label_is_whether_btc_was_higher_ten_days_later(data):
    close = data["BTC"].values
    expected = (close[10:] > close[:-10]).astype(float)
    assert np.array_equal(data["Target"].values[:-10], expected)
    assert data["Target"].iloc[-10:].isna().all()
    assert data["Target"].iloc[:-10].notna().all()
    assert 0.3 < data["Target"].mean() < 0.7


def test_an_unchanged_price_ten_days_later_counts_as_not_higher(market):
    btc, vix = market
    btc = btc.copy()
    day = btc.index[2000]
    btc.loc[day + pd.Timedelta(days=10), "Close"] = btc.loc[day, "Close"]
    assert regime.prepare(btc, vix).loc[day, "Target"] == 0.0


def test_features_of_a_day_do_not_change_when_later_prices_do(market, data):
    btc, vix = market
    cut = data.index[1500]
    earlier = regime.prepare(btc[btc.index <= cut], vix[vix.index <= cut])
    assert earlier.index[-1] == cut
    pd.testing.assert_frame_equal(earlier[regime.FEATURES], data.loc[:cut, regime.FEATURES])
    # a label needs the price ten days on, so only labels up to ten days before the cut exist
    assert np.array_equal(earlier["Target"].values[:-10], data.loc[:cut, "Target"].values[:-10])
    assert earlier["Target"].iloc[-10:].isna().all()

    changed = btc.copy()
    changed.loc[changed.index > cut, "Close"] *= 3.0
    after = regime.prepare(changed, vix)
    pd.testing.assert_frame_equal(after.loc[:cut, regime.FEATURES], data.loc[:cut, regime.FEATURES])
    assert not np.array_equal(after.loc[:cut, "Target"].values, data.loc[:cut, "Target"].values)
