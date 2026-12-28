"""
The dashboard's trading rules as plain functions.

DL.01.3.7.2.1.py is a Streamlit script: its data preparation, model and
backtest run as the page loads and cannot be imported. This module holds the
same logic in functions, so that it can be run without the dashboard, tested,
and rerun with one thing changed at a time (the random seed, the day the
model is refitted, the thresholds, the trend filter).

Nothing here changes the backtest's rules, which have been frozen since 19
March 2026.
tests/test_dashboard.py runs the dashboard script itself and checks that it
produces exactly what these functions produce.

The rules:
  * Eight daily features from BTC-USD and the VIX.
  * A gradient-boosting classifier of 60 one-split trees predicts whether BTC
    will be higher ten days later. In the backtest it is refitted every 60
    days on all data up to six months before that day.
  * Each day, on yesterday's close: if BTC is below its 200-day average, hold
    cash. Otherwise buy when the probability is above 0.51, sell when it is
    below 0.46, and keep the current position in between.
  * A switch costs 0.1%. Cash earns 4% a year.
"""

import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.utils.class_weight import compute_sample_weight

TRAIN_START = "2015-01-01"
TEST_START = "2021-01-01"
FREEZE_DATE = "2026-03-18"      # the day the rules were last changed; later days are unseen
FEATURES = ['Dist_SMA200', 'SMA_Cross', 'VIX_Norm', 'VIX_Change', 'Vol_20', 'RSI',
            'Volume_Ratio', 'Mom_20']
MODEL_PARAMS = dict(n_estimators=60, max_depth=1, learning_rate=0.03, subsample=0.5,
                    min_samples_leaf=120, random_state=42)
RETRAIN_INTERVAL = 60           # days between refits in the backtest
TRAINING_GAP_MONTHS = 6         # the model never sees the last six months
MIN_TRAINING_ROWS = 200
HORIZON = 10                    # days ahead the label looks
BUY_ABOVE = 0.51
SELL_BELOW = 0.46
CASH_RATE = 0.04                # a year, paid on days out of the market
COST = 0.001                    # per switch
DAYS_PER_YEAR = 365             # BTC trades every day
TICKERS = {"BTC": "BTC-USD", "VIX": "^VIX"}


# ----------------------------------------------------------------- data
def utc_today():
    """Midnight at the start of the current UTC day (Yahoo's BTC bars are UTC days)."""
    return pd.Timestamp(datetime.now(timezone.utc).date())


def completed_days(frame):
    """
    Drop today's row. Yahoo returns the current day as a bar that is still
    moving; the rules were tested on completed days only.
    """
    return frame[frame.index.normalize() < utc_today()]


def download(ticker, attempts=3):
    """Full daily history of one Yahoo ticker: Close and Volume, dates without a time zone."""
    import yfinance as yf
    for attempt in range(attempts):
        try:
            frame = yf.Ticker(ticker).history(period="max")[["Close", "Volume"]]
            if frame.empty:
                raise ValueError(f"no data for {ticker}")
            if frame.index.tz is not None:
                frame.index = frame.index.tz_localize(None)
            return frame
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(1)


def load_prices(end=None, cache_dir="data_cache", fetch=None):
    """
    Daily BTC-USD and VIX history up to and including `end` (default: yesterday,
    the last completed day; a later `end` is brought back to it).

    Downloaded once and kept in `cache_dir` (not tracked by git), so a second
    call with the same `end` reads the same files. Yahoo sometimes posts a
    finished day a few hours late; the files are named after the last BTC day
    actually received, so the missing day is asked for again next time.
    """
    last_complete = utc_today() - pd.Timedelta(days=1)
    end = min(pd.Timestamp(end), last_complete) if end else last_complete

    def paths(day):
        return {name: os.path.join(cache_dir, f"{name}_to_{day:%Y-%m-%d}.csv") for name in TICKERS}

    if not all(os.path.exists(path) for path in paths(end).values()):
        fetch = fetch or download
        frames = {name: fetch(ticker) for name, ticker in TICKERS.items()}
        frames = {name: frame[frame.index.normalize() <= end] for name, frame in frames.items()}
        end = frames["BTC"].index[-1].normalize()
        os.makedirs(cache_dir, exist_ok=True)
        for name, path in paths(end).items():
            if not os.path.exists(path):
                frames[name].to_csv(path, lineterminator="\n")
    # Always read the files back, so the first run and later runs see the same numbers.
    # Every digit must survive: pandas 3 reads them exactly by default, older versions
    # have to be asked (and pandas 3 warns when asked).
    exact = {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}
    read = {name: pd.read_csv(path, index_col=0, parse_dates=True, **exact)
            for name, path in paths(end).items()}
    return read["BTC"], read["VIX"]


def prepare(btc, vix):
    """
    Features and labels, one row per day BTC traded.

    The label of a day is 1 if BTC closed higher ten days later. The last ten
    days have no outcome yet and get no label (the dashboard labels them 0;
    they are never trained on, so the signals are the same either way).
    """
    btc = btc[btc.index >= TRAIN_START]
    vix = vix[vix.index >= TRAIN_START]
    data = pd.DataFrame()
    data['BTC'] = btc['Close']
    data['BTC_Volume'] = btc['Volume']
    data['VIX'] = vix['Close']
    data = data.ffill().dropna()

    data['SMA_200'] = data['BTC'].rolling(200).mean()
    data['SMA_50'] = data['BTC'].rolling(50).mean()
    data['Dist_SMA200'] = (data['BTC'] - data['SMA_200']) / data['SMA_200']
    data['SMA_Cross'] = (data['SMA_50'] / data['SMA_200']) - 1
    data['VIX_Norm'] = data['VIX'] / 100.0
    data['VIX_Change'] = data['VIX'].pct_change(5)
    data['Vol_20'] = data['BTC'].pct_change().rolling(20).std()
    data['RSI'] = 100 - (100 / (1 + data['BTC'].pct_change().rolling(14).apply(
        lambda x: x[x > 0].sum() / abs(x[x < 0].sum()) if abs(x[x < 0].sum()) > 0 else 1)))
    data['Vol_SMA20'] = data['BTC_Volume'].rolling(20).mean()
    data['Volume_Ratio'] = data['BTC_Volume'] / data['Vol_SMA20']
    data['Mom_20'] = data['BTC'].pct_change(20)
    data = data.dropna()

    ahead = data['BTC'].shift(-HORIZON) / data['BTC'] - 1
    data['Target'] = (ahead > 0.0).astype(float).where(ahead.notna())
    return data


# ---------------------------------------------------------------- model
def training_rows(data, day):
    """Every labelled row up to six months before `day`."""
    cutoff = day - relativedelta(months=TRAINING_GAP_MONTHS)
    return data[(data.index <= cutoff) & data['Target'].notna()]


def fit_model(train, seed=MODEL_PARAMS["random_state"]):
    """
    The classifier, with up and down days weighted to count equally. Each tree
    is grown on a random half of the rows, so the result depends on `seed`.
    """
    labels = train['Target'].astype(int)
    model = GradientBoostingClassifier(**dict(MODEL_PARAMS, random_state=seed))
    model.fit(train[FEATURES], labels, sample_weight=compute_sample_weight('balanced', labels))
    return model


def refit_days(days, interval=RETRAIN_INTERVAL, phase=0):
    """Positions in the test window where the model is refitted: the first day, then every `interval` days from `phase`."""
    return sorted({0} | set(range(phase, days, interval)))


def walk_forward(data, test_start=TEST_START, interval=RETRAIN_INTERVAL, phase=0,
                 seed=MODEL_PARAMS["random_state"]):
    """
    The model's probability that BTC will be higher in ten days, for every
    test day, refitting as the dashboard's backtest does.

    A refit on day d uses every row up to six months before d. `phase` moves
    the refit days later by that many days (0 to interval - 1); the first
    model is still fitted on the first test day. interval=1 refits every day,
    which is what the dashboard's live signal does.

    Returns (test rows, array of probabilities, list of (refit day, last training day)).
    """
    test = data[data.index >= test_start]
    dates = test.index
    probs = np.full(len(dates), 0.5)
    starts = refit_days(len(dates), interval, phase)
    model, refits = None, []
    for first, after in zip(starts, starts[1:] + [len(dates)]):
        train = training_rows(data, dates[first])
        if len(train) >= MIN_TRAINING_ROWS:
            model = fit_model(train, seed)
            refits.append((dates[first], train.index[-1]))
        if model is not None:
            probs[first:after] = model.predict_proba(test[FEATURES].iloc[first:after])[:, 1]
    return test, probs, refits


# ---------------------------------------------------------------- rules
def run_rules(test, probs, buy_above=BUY_ABOVE, sell_below=SELL_BELOW, use_trend=True,
              use_model=True, cash_rate=CASH_RATE, cost=COST):
    """
    Apply the rules day by day. Today's position is decided on yesterday's
    close and yesterday's probability, and earns today's return.

    use_trend=False drops the 200-day filter; use_model=False drops the model,
    leaving "in BTC whenever it closed above its 200-day average".

    Returns (value of 10,000 invested, positions). positions[k] is what was
    held from the close of day k to the close of day k + 1 (1 = BTC, 0 = cash),
    decided on day k. The last entry is a placeholder 0, as in the dashboard.
    """
    returns = test['BTC'].pct_change().fillna(0).values
    price = test['BTC'].values
    average = test['SMA_200'].values
    value, held = 10000.0, 0
    curve, positions = [value], []
    for i in range(1, len(test)):
        above = price[i - 1] > average[i - 1]
        prob = float(probs[i - 1])
        if use_trend and not above:
            target = 0
        elif not use_model:
            target = 1
        elif prob > buy_above:
            target = 1
        elif prob < sell_below:
            target = 0
        else:
            target = held
        earned = returns[i] if target == 1 else cash_rate / DAYS_PER_YEAR
        value = value * (1 + earned) * (1 - (cost if target != held else 0.0))
        curve.append(value)
        positions.append(target)
        held = target
    positions.append(0)
    return pd.Series(curve, index=test.index), np.array(positions)


def buy_and_hold(test):
    return test['BTC'] / test['BTC'].iloc[0] * 10000.0


def latest_signal(data):
    """
    What the rules say after the last row of `data`, as the dashboard's top
    panel computes it: a model fitted on everything up to six months before
    that day.

    Below the 200-day average the answer is always cash, as in the backtest.
    Returns (dict, fitted model).
    """
    last = data.iloc[-1]
    model = fit_model(training_rows(data, data.index[-1]))
    prob = float(model.predict_proba(data[FEATURES].iloc[[-1]])[0][1])
    above = bool(last['BTC'] > last['SMA_200'])
    if prob > BUY_ABOVE and above:
        signal = "BUY / LONG BTC"
    elif prob < SELL_BELOW:
        signal = "SELL / CASH"
    elif not above:
        signal = "BLOCKED (Bear Regime)"
    else:
        signal = "NEUTRAL / HOLD"
    return {"date": data.index[-1].strftime('%Y-%m-%d'), "price": float(last['BTC']),
            "probability": prob, "above_trend": above, "signal": signal}, model


# ------------------------------------------------------------- measures
def measures(curve):
    """
    Total return, yearly growth rate, volatility, worst drawdown and two
    Sharpe ratios: `sharpe` subtracts nothing (as the original README's did),
    `sharpe_over_cash` subtracts the 4% a year the rules are paid on cash.
    """
    daily = curve.pct_change().dropna()
    years = len(daily) / DAYS_PER_YEAR
    spread = daily.std()
    scale = np.sqrt(DAYS_PER_YEAR)
    return {"total_return": float(curve.iloc[-1] / curve.iloc[0] - 1),
            "cagr": float((curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1),
            "vol": float(spread * scale),
            "sharpe": float(daily.mean() / spread * scale) if spread > 0 else 0.0,
            "sharpe_over_cash": float((daily.mean() - CASH_RATE / DAYS_PER_YEAR) / spread * scale)
            if spread > 0 else 0.0,
            "max_drawdown": float((curve / curve.cummax() - 1).min()),
            "days": int(len(daily))}


def trades(positions, before=0):
    """Number of switches, counting the first one from the position held `before`."""
    return int((np.diff(np.concatenate([[before], positions])) != 0).sum())


def health_label(gap):
    """What the dashboard printed until December 2026, from the gap between the two accuracies alone."""
    return "Overfitting" if gap > 0.15 else "High Variance" if gap > 0.10 else "Robust"


def health_check(data):
    """
    The numbers behind the dashboard's "Model Health" panel: accuracy on the
    training rows, mean accuracy over five walk-forward folds of those rows,
    and the label the panel used to print from the gap between the two.

    Added here, on the same folds: what always answering "up" would have
    scored, and the accuracy with up days and down days weighted equally, on
    which any fixed answer scores 0.5. The model is trained with up and down
    days weighted equally, so the second is the fair yardstick for it.
    """
    train = training_rows(data, data.index[-1])
    features, labels = train[FEATURES], train['Target'].astype(int)
    train_accuracy = float(fit_model(train).score(features, labels))
    scores, always_up, balanced = [], [], []
    for fit_on, check_on in TimeSeriesSplit(n_splits=5).split(features):
        fold = fit_model(train.iloc[fit_on])
        answers = labels.iloc[check_on]
        scores.append(float(fold.score(features.iloc[check_on], answers)))
        always_up.append(float(answers.mean()))
        balanced.append(float(balanced_accuracy_score(answers,
                                                      fold.predict(features.iloc[check_on]))))
    gap = train_accuracy - float(np.mean(scores))
    return {"last_day": data.index[-1].strftime('%Y-%m-%d'),
            "trained_to": train.index[-1].strftime('%Y-%m-%d'),
            "train_accuracy": train_accuracy, "walk_forward_accuracy": float(np.mean(scores)),
            "fold_accuracy": scores, "gap": gap, "old_label": health_label(gap),
            "always_up_accuracy": float(np.mean(always_up)),
            "walk_forward_balanced_accuracy": float(np.mean(balanced))}
