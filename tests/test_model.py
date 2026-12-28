"""The classifier and the walk-forward: what it is trained on, when, and that it sees no future."""

import numpy as np
import pandas as pd
import pytest
from dateutil.relativedelta import relativedelta
from sklearn.ensemble import GradientBoostingClassifier

import regime


def test_the_published_settings():
    """The rules are frozen. A change to any of these numbers must fail here first."""
    assert regime.MODEL_PARAMS == dict(n_estimators=60, max_depth=1, learning_rate=0.03,
                                       subsample=0.5, min_samples_leaf=120, random_state=42)
    assert (regime.BUY_ABOVE, regime.SELL_BELOW) == (0.51, 0.46)
    assert (regime.RETRAIN_INTERVAL, regime.TRAINING_GAP_MONTHS, regime.HORIZON) == (60, 6, 10)
    assert (regime.CASH_RATE, regime.COST, regime.DAYS_PER_YEAR) == (0.04, 0.001, 365)
    assert (regime.TRAIN_START, regime.TEST_START) == ("2015-01-01", "2021-01-01")
    assert regime.MIN_TRAINING_ROWS == 200
    assert regime.FREEZE_DATE == "2026-03-18"


def test_training_rows_stop_six_months_before_the_day(data):
    day = pd.Timestamp("2022-08-31")
    rows = regime.training_rows(data, day)
    assert rows.index[0] == data.index[0]
    assert rows.index[-1] == pd.Timestamp("2022-02-28")     # six calendar months back
    assert len(rows) == (data.index <= "2022-02-28").sum()
    # near the end of the data the last ten days have no label and are left out
    late = regime.training_rows(data, data.index[-1] + relativedelta(months=6))
    assert late.index[-1] == data.index[-11]
    assert late["Target"].notna().all()


def test_fit_model_uses_the_published_settings_and_equal_class_weight(data):
    train = regime.training_rows(data, pd.Timestamp("2021-06-01"))
    model = regime.fit_model(train)
    for name, value in regime.MODEL_PARAMS.items():
        assert model.get_params()[name] == value

    labels = train["Target"].astype(int)
    assert 0.2 < labels.mean() < 0.8 and labels.mean() != 0.5
    weight = np.where(labels == 1, len(labels) / (2 * labels.sum()),
                      len(labels) / (2 * (len(labels) - labels.sum())))
    by_hand = GradientBoostingClassifier(**regime.MODEL_PARAMS).fit(
        train[regime.FEATURES], labels, sample_weight=weight)
    rows = data[regime.FEATURES].iloc[-300:]
    assert np.array_equal(model.predict_proba(rows), by_hand.predict_proba(rows))

    unweighted = GradientBoostingClassifier(**regime.MODEL_PARAMS).fit(train[regime.FEATURES], labels)
    assert not np.array_equal(model.predict_proba(rows), unweighted.predict_proba(rows))


def test_the_seed_changes_the_model(data):
    train = regime.training_rows(data, pd.Timestamp("2021-06-01"))
    rows = data[regime.FEATURES].iloc[-300:]
    published = regime.fit_model(train).predict_proba(rows)
    assert np.array_equal(published, regime.fit_model(train, seed=42).predict_proba(rows))
    assert regime.fit_model(train, seed=7).get_params()["random_state"] == 7
    assert not np.array_equal(published, regime.fit_model(train, seed=7).predict_proba(rows))


def test_refit_days():
    assert regime.refit_days(200) == [0, 60, 120, 180]
    assert regime.refit_days(181) == [0, 60, 120, 180]
    assert regime.refit_days(180) == [0, 60, 120]
    assert regime.refit_days(200, phase=7) == [0, 7, 67, 127, 187]
    assert regime.refit_days(200, phase=59) == [0, 59, 119, 179]
    assert regime.refit_days(5, interval=1) == [0, 1, 2, 3, 4]
    assert regime.refit_days(200, interval=90) == [0, 90, 180]


def test_walk_forward_refits_every_sixty_days_on_data_six_months_old(data, walk):
    test, probs, refits = walk
    assert test.index[0] == pd.Timestamp("2021-01-01") and test.index[-1] == data.index[-1]
    assert len(probs) == len(test) == 1095
    assert [day for day, _ in refits] == list(test.index[::60])
    for day, last_training_day in refits:
        assert last_training_day == day - relativedelta(months=6)
    assert ((probs > 0) & (probs < 1)).all()
    assert len(np.unique(probs)) > 50


def test_each_stretch_is_forecast_by_the_model_fitted_at_its_start(data, walk):
    test, probs, refits = walk
    for block in (0, 3, len(refits) - 1):
        first = 60 * block
        model = regime.fit_model(regime.training_rows(data, test.index[first]))
        expected = model.predict_proba(test[regime.FEATURES].iloc[first:first + 60])[:, 1]
        assert np.array_equal(probs[first:first + 60], expected)
    # one row at a time, as the dashboard does it, gives the same numbers
    model = regime.fit_model(regime.training_rows(data, test.index[60]))
    one_by_one = [model.predict_proba(test[regime.FEATURES].iloc[[i]])[0][1] for i in range(60, 75)]
    assert np.array_equal(probs[60:75], one_by_one)


def test_forecasts_do_not_change_when_later_prices_do(market, data, walk):
    btc, vix = market
    _, probs, _ = walk
    cut = pd.Timestamp("2022-09-15")
    earlier = regime.prepare(btc[btc.index <= cut], vix[vix.index <= cut])
    test, earlier_probs, _ = regime.walk_forward(earlier)
    assert test.index[-1] == cut
    assert np.array_equal(earlier_probs, probs[:len(earlier_probs)])


def test_phase_moves_the_refit_days_and_nothing_before_them(data, walk):
    test, probs, _ = walk
    _, shifted, refits = regime.walk_forward(data, phase=7)
    assert [day for day, _ in refits] == [test.index[0]] + list(test.index[7::60])
    assert np.array_equal(shifted[:7], probs[:7])
    assert not np.array_equal(shifted[7:60], probs[7:60])
    model = regime.fit_model(regime.training_rows(data, test.index[67]))
    assert np.array_equal(shifted[67:127], model.predict_proba(test[regime.FEATURES].iloc[67:127])[:, 1])


def test_seed_is_passed_to_every_refit(data, walk):
    test, probs, _ = walk
    _, other, _ = regime.walk_forward(data, seed=7)
    for first in (0, 60, 600):
        model = regime.fit_model(regime.training_rows(data, test.index[first]), seed=7)
        assert np.array_equal(other[first:first + 60],
                              model.predict_proba(test[regime.FEATURES].iloc[first:first + 60])[:, 1])
        assert not np.array_equal(other[first:first + 60], probs[first:first + 60])


def test_refitting_every_day(data):
    short = data[data.index <= "2021-01-12"]
    test, probs, refits = regime.walk_forward(short, interval=1)
    assert len(refits) == len(test) == 12
    for i in (0, 5, 11):
        model = regime.fit_model(regime.training_rows(short, test.index[i]))
        assert probs[i] == model.predict_proba(test[regime.FEATURES].iloc[[i]])[0][1]


def test_exactly_two_hundred_training_days_are_enough(data):
    # the first test day whose training rows number exactly 200, and the day before it
    day = next(d for d in data.index if len(regime.training_rows(data, d)) == 200)
    assert len(regime.training_rows(data, day - pd.Timedelta(days=1))) == 199
    short = data[data.index <= day + pd.Timedelta(days=30)]
    test, probs, refits = regime.walk_forward(short, test_start=day)
    assert refits[0] == (day, regime.training_rows(data, day).index[-1])
    assert (probs != 0.5).all()
    test, probs, refits = regime.walk_forward(short, test_start=day - pd.Timedelta(days=1))
    assert refits == [] and (probs == 0.5).all()          # 199 days on the only refit day


def test_with_too_little_history_the_forecast_is_one_half(data):
    start = data.index[0] + relativedelta(months=6) + pd.Timedelta(days=150)
    short = data[data.index <= start + pd.Timedelta(days=130)]
    test, probs, refits = regime.walk_forward(short, test_start=start)
    # about 150 training rows on day 0 and about 210 on day 60: only from the second
    # refit on are there the 200 rows the rules ask for
    assert len(regime.training_rows(short, test.index[0])) < 200
    assert len(regime.training_rows(short, test.index[60])) >= 200
    assert [day for day, _ in refits] == [test.index[60], test.index[120]]
    assert (probs[:60] == 0.5).all()
    assert (probs[60:] != 0.5).all()


class FakeModel:
    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, rows):
        return np.array([[1 - self.probability, self.probability]] * len(rows))


@pytest.mark.parametrize("probability, above, expected", [
    (0.60, True, "BUY / LONG BTC"),
    (0.51, True, "NEUTRAL / HOLD"),          # exactly on the threshold is not above it
    (0.48, True, "NEUTRAL / HOLD"),
    (0.46, True, "NEUTRAL / HOLD"),          # exactly on the threshold is not below it
    (0.40, True, "SELL / CASH"),
    (0.60, False, "BLOCKED (Bear Regime)"),
    (0.48, False, "BLOCKED (Bear Regime)"),  # the backtest holds cash below the average
    (0.40, False, "SELL / CASH"),
])
def test_latest_signal_follows_the_backtests_rule(data, monkeypatch, probability, above, expected):
    seen = {}

    def fake_fit(train, seed=42):
        seen["last_training_day"] = train.index[-1]
        return FakeModel(probability)

    monkeypatch.setattr(regime, "fit_model", fake_fit)
    frame = data.copy()
    frame.iloc[-1, frame.columns.get_loc("SMA_200")] = frame["BTC"].iloc[-1] * (0.9 if above else 1.1)
    signal, model = regime.latest_signal(frame)
    assert signal["signal"] == expected
    assert signal["above_trend"] is above
    assert signal["probability"] == probability
    assert signal["price"] == frame["BTC"].iloc[-1]
    assert signal["date"] == "2023-12-31"
    assert seen["last_training_day"] == pd.Timestamp("2023-06-30")
    assert isinstance(model, FakeModel)


def test_a_price_equal_to_its_average_is_not_above_it(data, monkeypatch):
    monkeypatch.setattr(regime, "fit_model", lambda train, seed=42: FakeModel(0.60))
    frame = data.copy()
    frame.iloc[-1, frame.columns.get_loc("SMA_200")] = frame["BTC"].iloc[-1]
    assert regime.latest_signal(frame)[0]["signal"] == "BLOCKED (Bear Regime)"


def test_latest_signal_uses_a_model_fitted_six_months_back(data):
    signal, model = regime.latest_signal(data)
    by_hand = regime.fit_model(regime.training_rows(data, data.index[-1]))
    assert signal["probability"] == by_hand.predict_proba(data[regime.FEATURES].iloc[[-1]])[0][1]
    assert np.array_equal(model.feature_importances_, by_hand.feature_importances_)


def test_health_label_is_the_old_rule():
    assert regime.health_label(0.16) == "Overfitting"
    assert regime.health_label(0.15) == "High Variance"
    assert regime.health_label(0.11) == "High Variance"
    assert regime.health_label(0.10) == "Robust"
    assert regime.health_label(-0.05) == "Robust"


def test_health_check_by_hand(data):
    result = regime.health_check(data)
    train = regime.training_rows(data, data.index[-1])
    features, labels = train[regime.FEATURES], train["Target"].astype(int)
    assert result["last_day"] == "2023-12-31" and result["trained_to"] == "2023-06-30"
    assert result["train_accuracy"] == regime.fit_model(train).score(features, labels)

    n = len(train)
    size = n // 6                     # five folds: each check block is a sixth of the rows
    scores, ups, balanced = [], [], []
    for fold in range(5):
        fit_end = n - (5 - fold) * size
        check = slice(fit_end, fit_end + size)
        model = regime.fit_model(train.iloc[:fit_end])
        scores.append(model.score(features.iloc[check], labels.iloc[check]))
        ups.append(labels.iloc[check].mean())
        said_up = model.predict(features.iloc[check]) == 1
        rose = labels.iloc[check].values == 1
        balanced.append((said_up[rose].mean() + (~said_up)[~rose].mean()) / 2)
    assert result["fold_accuracy"] == pytest.approx(scores, abs=1e-15)
    assert result["walk_forward_accuracy"] == pytest.approx(np.mean(scores), abs=1e-15)
    assert result["always_up_accuracy"] == pytest.approx(np.mean(ups), abs=1e-15)
    assert result["walk_forward_balanced_accuracy"] == pytest.approx(np.mean(balanced), abs=1e-12)
    assert result["walk_forward_balanced_accuracy"] != pytest.approx(np.mean(scores), abs=1e-6)
    assert set(result) == {"last_day", "trained_to", "train_accuracy", "walk_forward_accuracy",
                           "fold_accuracy", "gap", "old_label", "always_up_accuracy",
                           "walk_forward_balanced_accuracy"}
    assert result["gap"] == pytest.approx(result["train_accuracy"] - np.mean(scores), abs=1e-15)
    assert result["old_label"] == regime.health_label(result["gap"])
