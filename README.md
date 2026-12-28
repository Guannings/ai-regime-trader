# ai-regime-trader

A rule that holds either Bitcoin or cash, with a Streamlit dashboard. A small
gradient-boosting model gives a probability that BTC will be higher ten days
later. The rule buys when it is above 0.51, sells when it is below 0.46, and
holds cash whenever BTC is below its 200-day average.

**The backtest's rules have not been changed since 19 March 2026.** In
December 2026 they were rerun without the dashboard, the published numbers
were checked, and the rules were tried on days for which no result had been
seen. This page reports what that found.

The original write-up from March 2026 is kept
[further down](#the-original-write-up-march-2026) as it was written.
[Where it does not hold up](#where-the-original-write-up-does-not-hold-up) is
listed before it.

## What the check found

**In short.** The headline (+215.2% against +142.5% for buying and holding) reproduces to the digit, and it sits near the top of a wide spread.
Change the model's random seed and the day its refitting cycle starts, and
the same rules return anywhere from +32.1% to +362.6% on the same days. What the rules do reliably is hold BTC about half as
often as a plain 200-day filter, which makes for smaller losses on the way.
In 2018 to 2020 and on the tuned days a typical rerun also earned about as
much as the filter (with idle cash paid 4% a year, as the dashboard assumes:
section 6). Whether the model has anything to do with that is not shown, and
the answer depends on the year the count starts.
Counted from 2018, a version of the rules that knows nothing returns at least as much as the rerun it is copied from 15% of the time. Counted from 2017, a year in which 199 of the 200 reruns never bought while BTC rose 14-fold, 58% of the time. The model's ten-day forecasts have scored like a coin
since 2021.

`python evaluate.py` produces every number below and writes it to
[`results/`](results/). Prices are Yahoo Finance daily closes up to 25 December 2026. Three stretches of days are kept
apart:

- **2018 to 2020** (1,095 days). No backtest in this repository ever covered these
  years, so no trading result from them was seen while the rules were tuned.
- **1 January 2021 to 18 March 2026** (1,902 days). The backtest the rules were tuned on. The published
  headline comes from here.
- **Since the freeze**: the 282 days from 19 March 2026 to 25 December 2026. The backtest's rules have not changed in that time.

![Growth of 1 in 2018 to 2020 and from 2021 on: the rules as published, 200 reruns with a random seed and start day, the 200-day filter alone, and BTC bought and held](results/equity.png)

| | 2018 to 2020: return | Worst drawdown | 2021 to 18 March 2026: return | Worst drawdown | Since the freeze: return |
|---|---|---|---|---|---|
| **The rules as published**¹ | +134.7% | −46.0% | +215.2% | −22.3% | −7.2% |
| The rules, typical rerun² | +116.4% | −47.7% | +141.7% | −27.6% | +5.0% |
| In BTC above its 200-day average, otherwise cash (no model) | +101.1% | −66.7% | +145.3% | −63.9% | +5.0% |
| BTC, bought and held | +112.4% | −81.5% | +142.5% | −76.6% | −30.0% |
| The model without the 200-day filter | +108.1% | −49.1% | +107.3% | −50.1% | −38.2% |
| Cash at 4% a year | +12.7% | 0.0% | +23.2% | 0.0% | +3.1% |

¹ In 2018 to 2020 the published seed needs a start day for its 60-day
refitting cycle, and the result depends on it. The figure shown carries the published calendar back: refits on 17 January 2018 and every 60 days from there, which lands on 1 January 2021. Restarting the cycle on 1 January 2018 instead gives +85.2%
(section 5).

² The middle value of 200 reruns, each with a random seed for the model and a random
start day for its 60-day refitting cycle. Each column's middle value is taken
separately, so the row is not one single run.

Returns are totals for the stretch, not yearly rates. The worst drawdown is
the largest fall from an earlier peak. Every rule pays 0.1% per switch and
earns 4% a year on cash, as the dashboard assumes; buying and holding is not
charged for its one purchase.

### 1. The headline reproduces

On the prices it was tuned on, the code as committed on 19 March 2026
gives +215.2%, a Sharpe ratio (return per unit of risk) of 1.03, a worst drawdown of −22.3% and 46 trades: the old README's figures exactly. Buying and holding comes to +142.5% with a Sharpe ratio of 0.58 and a worst drawdown of −76.6%; the
old README's "+144%" was probably read while that day's price was still
moving.

### 2. Choices that should not matter move the result a long way

| What was changed, everything else as published | Reruns | Return on the tuned days: lowest / middle / highest | Reruns ahead of the published run |
|---|---|---|---|
| The model's random seed | 100 | +56.2% / +161.0% / +267.1% | 4 |
| The day the 60-day refitting cycle starts | 60 | +33.7% / +148.0% / +277.4% | 4 |
| Both at once, drawn at random | 200 | +32.1% / +141.7% / +362.6% | 21 |
| Either threshold moved by 0.01 | 8 | +112.5% / +146.3% / +196.1% | 0 |
| Every price changed by about one part in 10,000 | 10 (10 changed a position) | +134.9% / +202.2% / +273.8% | 5 |
| Every price changed by about one part in 100,000 | 10 (7 changed a position) | +164.4% / +215.2% / +256.3% | 4 |
| Every price changed by about one part in ten billion | 10 (none changed a position) | +215.2% / +215.2% / +215.2% | 0 |

The first two rows include the published run itself.

- **The seed.** The model grows each of its 60 small trees on a random half
  of the data, and the seed decides which halves. Nothing about the market
  depends on it, yet the result moves between +56.2% and +267.1%.
- **The start day.** The model is refitted every 60 days. Which day that
  cycle starts on is an accident of when the backtest begins.
- **The thresholds.** 0.51 and 0.46 sit on a peak:
  all 8 neighbouring pairs return less, and of the 85 pairs tried only 3 return more and none has a higher Sharpe ratio.

  ![Total return on the tuned days for each pair of thresholds](results/thresholds.png)

- **The prices.** A change of about one part in ten billion does nothing: the
  model reads its inputs to about seven digits. A change of about one part in 100,000, which is half a dollar on a 50,000-dollar price, moves the headline anywhere between +164.4% and +256.3%. Yahoo
  revises its history now and then, so a rerun on a fresh download can land
  well away from the published figure.
- **How it got there.** The commit history records it. Three commits in the
  two hours after the conversion to BTC on 19 March 2026 took the same
  backtest from 72.7% to 88.3%, to 131.6% and to 215.2%. The last one moved
  the thresholds from 0.52 and 0.45, shortened the refitting cycle from 90
  days and added a feature.

Two things make such small changes matter.

- The model's probabilities hardly move. On 90% of days they lie between 0.44 and 0.61, and on 47% of days they lie between the two thresholds, which are 0.05
  apart. Another seed moves a day's probability by 0.005 on a typical day, and that changes the position held on 5.4% of days.
- A few trades carry the result. Of the 23 stays in BTC on the tuned days, 11 made money. The stay from 23 October 2023 to 18 March 2024 returned +104.0% and accounts for 62% of all the growth; the best three account for 99.5% of it; the other 20 together lost 11.0%. A run
  that leaves that one trade early ends far lower.

### 3. The model's forecasts: a coin since 2021, perhaps a little better before

The model is trained to say whether BTC will be higher ten days later. Two
ways of scoring it:

- **Ranking.** Take a day after which BTC rose and one after which it fell.
  How often did the model give the first the higher probability? Guessing
  gets 50%.
- **Up or down.** Read a probability above one half as "up". Of the days BTC
  rose, what share did the model call up, and of the days it fell, what share
  did it call down? The average of the two. Always giving the same answer
  gets 50%.

| | Ranking | The same forecasts moved to the wrong days³ | Up or down |
|---|---|---|---|
| 2018 to 2020 | 55.6% | 42.7% to 56.3% | 50.0% |
| 2021 to 18 March 2026 (tuned on) | 48.8% | 44.2% to 55.9% | 50.8% |
| Since the freeze | 50.4% | 35.3% to 64.8% | 52.7% |

³ The forecasts are shifted by 30 days or more, so that they no longer belong
to their days, and scored again. The range shown holds 95% of those scores. A
score inside this range cannot be told apart from guessing.

Across the 200 random reruns the ranking score runs from 48.0% to 50.7% on the tuned days and from 52.9% to 57.0% in 2018 to 2020. 2018 to 2020 is the model's best stretch. For the
published seed its ranking score there is high without being outside the
range (64 of the 1,037 shifted versions of its forecasts scored at least as well), and 8 of the 200 reruns score above the top of the range shown. Its
up-or-down calls in those years were no better than guessing.
Counted from 2017 instead of 2018, the published seed's ranking score is 52.3%, which 395 of its 1,402 shifted versions match or beat. From 2021 on, tuned on or not, not one of the 200 reruns leaves the range.

The dashboard's own check pointed the same way in March. On prices to 18 March 2026 its "Model Health" panel gives a walk-forward accuracy of 46.0%, where always answering "up" would have scored 55.8%; with up days and down days counted equally the accuracy is 48.0%, against 50% for guessing. The
panel printed "✅ Model is Robust". That label only compared the accuracy
with the training accuracy (55.3%) and called anything within ten points robust.
On prices to 25 December 2026 the three figures are 48.4%, 54.1% and 50.2%, and the old rule would still print "Robust". The panel
now prints no verdict, only the three figures and what each is measured
against.

### 4. What a typical rerun of the rules does

Leave the published seed and start day aside and take the 200 random reruns.

| | 2018 to 2020 | 2021 to 18 March 2026 |
|---|---|---|
| Returned more than the 200-day filter alone | 126 of 200 | 93 of 200 |
| Returned more than buying and holding | 111 of 200 | 99 of 200 |
| Higher Sharpe ratio than the filter alone | 173 of 200 | 183 of 200 |
| Higher Sharpe ratio than buying and holding | 171 of 200 | 189 of 200 |
| Smaller worst drawdown than the filter alone | 200 of 200 | 200 of 200 |

So a typical rerun earns about what the plain filter earns while holding BTC
about half as often: it holds BTC on 21% of days in 2018 to 2020 and 30% on the tuned days, where the filter alone holds it on 49% and 58%. Less time in the market usually
means a smaller worst loss, whatever picks the days. Earning as much in half
the time is the part that needs explaining.

To see how much of it depends on the forecasts, the rules were also run on *shifted
copies* of the model's forecasts: the same numbers moved 30 days or more away
from the days they belong to, with the same thresholds and the same trend
filter. A shifted copy knows nothing about the day it is used on.

- Shifted copies also had a smaller worst drawdown than the filter alone:
  96% of them in 2018 to 2020 and 89% on the tuned days, for the copies of the published run. Holding BTC
  less is enough for that.
- They do not usually keep up with the filter's return:
  the typical copy of the published run returned +23.9% in 2018 to 2020, against +101.1% for the filter alone.
- **Counted from 2018**, where no result had been seen, each of the 200
  reruns was set against copies of its own forecasts:
  the typical rerun is matched on return by 15% of them and on Sharpe ratio by 18% (the middle values over the reruns;
  its copies hold BTC on 18% of days, the reruns on 21%). Its worst drawdown is no better than its
  copies': 57% of them have one as small. The published seed on the
  carried-back calendar does a little better than that:
  10% of its copies return as much and 11% have a Sharpe ratio as high. This is evidence in the model's favour, and
  it is weak.
- **Counted from 2017**, it is gone. 199 of the 200 reruns do not hold BTC on a single day of 2017, while BTC rises 1,318%. The other one bought on a probability of 0.510004, a hair over the 0.51 threshold, and held for 138 days.
  Over 2017 to 2020 the typical rerun returns +138.9%, against +2,651.0% for the filter alone and +2,805.0% for buying and holding; none of the 200 has a higher Sharpe ratio than the filter alone or than buying and holding; and
  the typical rerun is matched on return by 58% of its own copies and on Sharpe ratio by 53%. A version that knows nothing does as well about as
  often as not.
- **On the tuned days** the published run beats nearly all of its own copies:
  9.4% return as much, 3.2% have a Sharpe ratio as high and 0.2% a drawdown as small. That is what choosing the features, the settings and
  the thresholds on those same days produces, so it is not evidence.

2018 was chosen as the start of the earlier stretch after seeing both
results, and it is the choice that is kinder to the rules. Nothing here shows
that the model adds to the filter.

### 5. Away from the tuned days the published version has no stable result

- **2018 to 2020.** With the published refit calendar carried back, the published seed returns +134.7%, ahead of the filter alone (+101.1%) and of buying and holding (+112.4%). With the cycle restarted on 1 January 2018 it returns +85.2%, behind both. Over all 60 start days it runs from +36.8% to +266.0%, with +132.7% in the middle; 41 of the 60 beat the filter.
- **Since the freeze.** −7.2%, against +5.0% for the filter alone and +3.1% for cash, while BTC fell 30.0%. The whole gap to the filter comes from one sale: on 10 September 2026 the probability was 0.4590, just under the 0.46 threshold, the rules sold, and BTC rose 13.1% over the 11 days they were out. 193 of the 200 random reruns did better, and 111 of them ended exactly where the filter alone did, because there the model changed nothing.
- **Doing well on the tuned days does not carry over.** A rerun that did
  well there was no more likely to do well elsewhere: across the 200 reruns,
  the rank correlation between its return on the tuned days and its return in 2018 to 2020 is −0.13, and with its return since the freeze −0.04.

None of this is enough to judge the published version, for or against. The 282 days since the freeze hold only 4 trades,
so on their own they settle little, and the three earlier years depend on the
start day.

### 6. Smaller points

- **Cash at 4%.** The backtest pays 4% a year on cash from 2021, when
  short-term rates were near zero, and the rules sit in cash most of the
  time. With cash earning nothing the published run returns +172.4% instead of +215.2%. The typical rerun then returns +96.8% in 2018 to 2020, against +89.2% for the filter alone and +112.4% for buying and holding, and +109.6% on the tuned days, against +124.9% and +142.5%. 71 of the 200 random reruns then beat buying and holding in 2018 to 2020 instead of 111, and 55 instead of 99 on the tuned days. Against the filter alone, which sits in cash too, the counts are 113 and 73 instead of 126 and 93. Neither
  assumption fits every year: short-term dollar rates were near zero in 2020
  and 2021 and above 4% in 2023 and 2024.
- **Sharpe ratios.** The old README's Sharpe ratios subtracted no risk-free
  rate while the strategy was paid 4% on cash. Measured over that 4%, they are 0.86 for the rules and 0.51 for buying and holding.
- **The live signal and the backtest differ.** The dashboard's live signal
  refits the model every day; the backtest refits it every 60 days.
  Refitted daily, the backtest gives +208.1% on the tuned days and −0.4% since the freeze.
- **Why the model sat out 2017.** In 2017 the published seed's probability stays below 0.51 on all 365 days (it peaks at 0.504). Too little data is only
  part of the reason: the first model of 2017 had under a year of it, but
  the models refitted from 21 July 2017 on had 552 to 669 days (the first model of 2018 had 713), and they never said buy either.
- **For scale.** BTC closed at 29,374 dollars on 1 January 2021, 71,246 on 18 March 2026 and 49,856 on 25 December 2026.

## What this check does not show

- It is one asset, one data source and one path of history. Three years and
  nine months of days without a seen result are evidence, not proof.
- 2018 to 2020 is untouched in the sense that matters most, not in every
  sense. No trading result from those years was ever looked at, but they were
  part of the data behind the dashboard's accuracy check, and the March
  commits used that check when they settled on one-split trees.
- Trades are filled at the same close the signal is computed on, at a cost of
  0.1% and nothing more for slippage.
- The shifted copies are a description, not a formal test: the reruns share
  one price history and are not independent draws.
- Nothing here was ever traded.
- `results/summary.json` records the checksums of the price files it was made
  from. A fresh download can differ from them (section 2).

## Running it

```bash
pip install -r requirements.txt     # or requirements-lock.txt: the exact versions behind results/
streamlit run DL.01.3.7.2.1.py      # the dashboard
python evaluate.py                  # the check on this page: about 4 minutes on 8 cores
python evaluate.py --quick          # a small version, under a minute, written to results_quick/
python -m pytest -q                 # the tests: about 4 minutes, nothing is downloaded or emailed
```

The dashboard is also hosted at
<https://ai-regime-trader-dl-01-3-7-2-1.streamlit.app>. It goes to sleep when
unused and offers a button to wake it.

| File | What it is |
|---|---|
| `DL.01.3.7.2.1.py` | The dashboard. The backtest's rules are written out in it as published. |
| `regime.py` | The same rules as functions that can be imported. A test runs the dashboard and checks that the two agree exactly. |
| `evaluate.py` | The check reported on this page. |
| `results/` | Its output: `summary.json`, five tables and two charts. |
| `tests/` | Tests on a made-up market; nothing is downloaded. |
| `run_bot_headless.py`, `send_email.py`, `.github/workflows/daily_bot.yml` | A daily email of the signal. See below. |
| `legacy/DL.01.3.7.2.py` | The January 2026 version for SPY and SSO, kept for the record. Nothing uses it. |

**The daily email was not being sent.** The repository has no mail settings,
and since at least 19 March 2026 the scheduled job could not have sent
anything: it never installed a package the mailer imports, the import failed,
and the script printed "Skipping email" and reported success. 54 of the 56
scheduled runs that GitHub still lists (23 April to 17 June 2026) are marked
as successes; GitHub then switched the job off for inactivity. The job now
fails when it cannot send. To use it, add `EMAIL_USER` and `EMAIL_PASS` under
Settings, Secrets and variables, Actions, and enable the workflow again.
GitHub switches a scheduled job off after 60 days without activity in the
repository.

## Corrections, December 2026

The backtest's rules were not changed. These things were:

- **Today's unfinished bar.** The dashboard and the bot took their live
  signal from the current day's price while it was still moving. The rules
  were tuned on daily closes, so both now leave today's bar out.
- **"Hold" below the average.** With BTC below its 200-day average and the
  probability between the two thresholds, the dashboard said "hold the
  current position" while the backtest was in cash. It now says the trade is
  blocked, as the backtest does.
- **"Model is Robust".** The health panel prints no verdict any more. It
  shows the accuracy next to what always answering "up" would score, and the
  accuracy with up and down days counted equally, on which guessing scores
  50% (section 3).
- **The report card.** The dashboard's classification report graded a
  different rule from the backtest (a single 0.50 threshold) and counted the
  last ten days, which have no outcome yet, as falls. It now grades the
  positions the backtest held, on the days that have an outcome.
- **Wording.** "Institutional-Grade Crypto Safety System" is gone from the
  banner, and the dashboard carries a short note linking to this page. The
  hint "Confidence is low (45-55%)" now gives the real thresholds.
- **The bot.** It reported success without sending (above). It now fails
  instead, also when yesterday's prices are not in yet; it says which day's
  close the signal is based on, and uses the dashboard's label
  "NEUTRAL / HOLD" where it said "NEUTRAL (Hysteresis)".
  The mailer no longer prints the address it sends to and passes on a refusal
  from the mail server without its text, since the log of a public repository
  is public.
- **Housekeeping.** `requirements.txt` was a single line with old Mac line
  endings; `requirements-lock.txt` pins the versions used here; the unused
  SPY/SSO script moved to `legacy/`; tests and a test workflow were added.
  The legal disclaimer that used to open this page now closes it, word for
  word.

## Where the original write-up does not hold up

Phrases in italics are quoted from the write-up below.

| The write-up says | What the check found |
|---|---|
| The results table: +215% against +144%, Sharpe 1.03 against 0.58, max drawdown −22% against −77%, 46 trades | Reproduced: +215.2% against +142.5%, 1.03 against 0.58, −22.3% against −76.6%, 46 trades. All of it is the published run on the days it was tuned on (sections 1 and 2). |
| The model health table: training 55.5%, walk-forward 46.2%, gap 9.4%, "Robust" | Those are the figures of the settings one commit earlier; the table was not updated after the last change. With the published settings the same check gives 55.3%, 46.0% and a gap of 9.3 points. "Robust" only meant that gap was under ten points (section 3). |
| *demonstrates a significant risk-adjusted return advantage* | True of the published run on the tuned days. A typical rerun also has a higher Sharpe ratio than buying and holding (189 of 200 on the tuned days, 171 of 200 in 2018 to 2020), from holding BTC about half as often; counted from 2017, none does. Nothing shows that the model earns it (section 4). |
| *The strategy outperforms passive Buy & Hold by +71 percentage points* | The published run is 72.7 points ahead on the completed day. The middle one of the 200 random reruns returns +141.7%, 0.8 points behind buying and holding. |
| *strictly preventing look-ahead bias* | The backtest itself uses no future prices; tests check that. But the features, the model settings and the thresholds were chosen by looking at that same backtest, which is another way of using the future (section 2). |
| *Tuned for robustness* | Tuned on the backtest's return, drawdown and Sharpe ratio and on the health panel's gap, as the commit messages record. |
| *to penalize the model heavily for missing Sell signals* | With these weights the model says "up" on 32% of the tuned days, although BTC was higher ten days later on 52% of them. |
| *mirroring the live system's behavior* | The live signal refits every day, the backtest every 60 days (section 6). |
| *demonstrates the strategy's robustness across different training periods* | Moving the day the refitting cycle starts moves the result from +33.7% to +277.4% (section 2). |
| *The algorithm successfully acts as a "Crypto Regime Detector."* | The 200-day filter does the detecting. The model's forecasts have scored like a coin since 2021 (section 3). |
| *Large Language Models (Gemini)* | That is how the list of tools read. The conversion to BTC and its tuning on 19 March 2026 were done with Claude Opus 4.6, as those commits record. Corrected below. |

## The original write-up (March 2026)

*Kept as it was written. Its numbers are those of the published run on the
days it was tuned on. Two things differ from the page as it stood: the list
of tools under "Development Methodology" has been corrected, and the legal
disclaimer that used to open the page now closes it, word for word.*

# **Dynamic Regime-Switching Algorithm for Bitcoin (BTC)**

Author: [PARVAUX]

Date: March 2026

Tech Stack: Python, Scikit-Learn (Gradient Boosting), Streamlit, yfinance

**1. Executive Summary**

This project implements a Machine Learning based trading strategy designed to capture the upside of **Bitcoin (BTC-USD)** while mitigating the inherent risks of extreme drawdowns during bear markets.

The system utilizes a Gradient Boosting Classifier to predict short-term market regimes, reinforced by a Hard Logic Regime Filter (200-Day SMA) to override AI signals during structural market downturns. Backtesting on data from 2021-2026 demonstrates a significant risk-adjusted return advantage over a passive "Buy & Hold" strategy, specifically by minimizing max drawdowns during the 2022 crypto crash.

**2. Investment Thesis**

Bitcoin offers exceptional upside potential but suffers from extreme volatility, with historical drawdowns of 50-80% during bear markets. A passive "Buy & Hold" strategy exposes the investor to the full brunt of these drawdowns.

Hypothesis: A "Blind Buy & Hold" strategy on BTC is psychologically and financially challenging due to extreme volatility.

Solution: A Regime-Switching Model is required to identify "Safe" (Bull) vs. "Dangerous" (Bear) periods. The algorithm moves to 100% Cash (Risk-Free Rate) during dangerous regimes to preserve capital, re-entering BTC only when conditions favor momentum.

**3. Methodology & Architecture**
**A. Feature Engineering**

The model inputs 8 technical and volatility derivatives rather than raw price, normalizing data for machine learning:

* Market Fear: VIX Index (Normalized), VIX 5-Day Momentum (early warning of volatility shifts), & Rolling Volatility (20-Day).

* Trend Extension: Distance from 200-Day SMA, 50/200 SMA Cross Ratio (golden/death cross signal).

* Momentum: RSI (14-Day Relative Strength Index) and 20-Day Price Momentum to detect overbought/oversold conditions and trend strength.

* Volume: Volume Ratio (current volume vs 20-day average) to detect unusual trading activity.

**B. The AI Core (Gradient Boosting)**

A Gradient Boosting Classifier was selected over Neural Networks (LSTM/Transformers) due to its robustness with tabular data and resistance to noise.

* Decision Stumps: The model uses max_depth=1 (decision stumps), meaning each tree can only make a single split. This prevents the model from memorizing multi-feature noise patterns and forces it to learn only the strongest individual signals. This was a critical design choice — deeper trees (max_depth=3) were found to overfit on BTC's noisy data.

* Hyperparameters: Tuned for robustness (n_estimators=60, max_depth=1, learning_rate=0.03, subsample=0.5, min_samples_leaf=120, random_state=42).

* Class Balancing: Applied sample_weights = compute_sample_weight(class_weight='balanced', y=y_train) to penalize the model heavily for missing Sell signals, countering the dataset's inherent Bullish bias.

* Expanding Window Retraining: The model retrains every 60 days on all available data up to 6 months before the prediction date. This allows the model to adapt to evolving market conditions while maintaining a gap to prevent label leakage from the 10-day forward return target.

**C. The "Safety Valve" (Regime Filter)**

To prevent "AI Hallucinations" during black swan events, a hard-coded logic layer acts as a circuit breaker:

Rule 1 (Trend Filter): If BTC < 200-Day SMA, the system is forced to CASH, regardless of AI confidence.

Rule 2 (Hysteresis): To minimize transaction costs (churn), the model requires a confidence buffer (>51% to Buy, <46% to Sell). Signals in the "Gray Zone" result in holding the current position.

D. Overfitting Mitigation & Robustness

To prevent the model from memorizing historical noise ("looking back"), the following constraints were architected into the system:

* Walk-Forward Validation: Unlike standard cross-validation which shuffles time, this project utilized **Time Series Split** validation (5 folds). This simulates real-world conditions by training only on past data and testing on future data, strictly preventing look-ahead bias.

* Decision Stumps (max_depth=1): The single most impactful overfitting mitigation. Each tree makes only one binary split, forcing the ensemble to learn simple, robust signals rather than complex noise patterns. Combined with min_samples_leaf=120, this prevents the algorithm from creating hyper-specific rules based on outlier days. The training-to-CV gap was reduced from 16.8% (Overfitting) to 9.4% (Robust) by switching from max_depth=3 to max_depth=1.

* Stochastic Gradient Boosting: A subsample=0.5 parameter was implemented, forcing the model to train on random 50% subsets of data for each tree. This introduces randomness that penalizes variance and improves generalization.

* Periodic Retraining: The backtest simulation retrains the model every 60 days using an expanding window, mirroring the live system's behavior. This prevents look-ahead bias in the performance results and demonstrates the strategy's robustness across different training periods.

**4. Performance Validation**

The strategy was validated using Walk-Forward Cross-Validation (Time Series Split) to prevent look-ahead bias.

Backtesting on 2021–2026 data (including the 2022 crash and 2023–2025 recovery) with 0.1% transaction costs per trade:

| Metric | AI Strategy | Passive Buy & Hold |
|---|---|---|
| Total Return | +215% | +144% |
| Max Drawdown | -22% | -77% |
| Sharpe Ratio | 1.03 | 0.58 |
| Total Trades | 46 | N/A |

Model Health (Walk-Forward CV):

| Metric | Value |
|---|---|
| Training Accuracy | 55.5% |
| Walk-Forward CV | 46.2% |
| Gap | 9.4% |
| Status | Robust |


**5. Conclusion**

The algorithm successfully acts as a "Crypto Regime Detector." It does not attempt to predict exact daily price movements (which is stochastic) but rather identifies the underlying state of the market. The strategy outperforms passive Buy & Hold by +71 percentage points while reducing maximum drawdown from -77% to -22% — a 3.5x improvement in downside protection. The Sharpe ratio of 1.03 demonstrates strong risk-adjusted returns for a crypto strategy.

=============================================================================
# Development Methodology
**The core financial strategy—including the Regime-Switching logic, Hysteresis filters, and drawdown mitigation—was conceptualized and architected by the author.**

This project was built using an AI-Accelerated Workflow.

Large Language Models (Gemini for the January 2026 SPY/SSO version; Claude Opus 4.6 for the conversion to BTC and its tuning in March 2026) were utilized to accelerate syntax generation and boilerplate implementation, allowing the focus to remain on quantitative logic, parameter tuning, and risk management validation. The December 2026 check on this page (`regime.py`, `evaluate.py`, the tests and the corrections listed above) was written with Claude Code.

=============================================================================
# **IMPORTANT LEGAL DISCLAIMER AND RISK DISCLOSURE**

**1. GENERAL DISCLAIMER**

The content, signals, data, and software provided herein (collectively, the "System") are for informational, educational, and research purposes only. The Creator and associated contributors (the "Authors") are not registered financial advisors, broker-dealers, or investment professionals. Nothing in this System constitutes personalized investment advice, a recommendation to buy, sell, or hold any security or cryptocurrency, or a solicitation of any offer to buy or sell any financial instruments.

**2. NO FIDUCIARY DUTY**

You acknowledge that no fiduciary relationship exists between you and the Authors. All investment decisions are made solely by you at your own discretion and risk. You agree to consult with a qualified, licensed financial advisor or tax professional before making any financial decisions based on the outputs of this System.

**3. RISK OF LOSS (CRYPTOCURRENCY)**

Trading in cryptocurrency markets, particularly **Bitcoin (BTC)**, involves a high degree of risk and may not be suitable for all investors.

* Volatility Risk: Bitcoin is extremely volatile and can experience 50%+ drawdowns within weeks. You may sustain a total loss of your initial invested capital.

* Regulatory Risk: Cryptocurrency regulations vary by jurisdiction and may change without notice, potentially affecting your ability to trade, hold, or withdraw BTC.

* Custodial Risk: Digital assets may be lost due to exchange failures, hacking incidents, or loss of private keys.

* Market Manipulation: Cryptocurrency markets are less regulated than traditional securities markets and may be subject to manipulation, wash trading, and other fraudulent activities.

**4. HYPOTHETICAL PERFORMANCE DISCLOSURE**

The results presented in this dashboard, including backtests and historical simulations, are hypothetical. Hypothetical or simulated performance results have certain inherent limitations. Unlike an actual performance record, simulated results do not represent actual trading. Also, since the trades have not actually been executed, the results may have under- or over-compensated for the impact, if any, of certain market factors, such as lack of liquidity. No representation is being made that any account will or is likely to achieve profits or losses similar to those shown. Past performance is not necessarily indicative of future results.

**5. ALGORITHMIC AND TECHNICAL RISKS**

The System relies on artificial intelligence, machine learning models (specifically Gradient Boosting Classifiers), and third-party data feeds (Yahoo Finance).

The AI model is trained on historical data and may fail to predict future market regimes, "Black Swan" events, or structural market changes.

The System relies on external API data which may be delayed, inaccurate, or unavailable. The Authors do not guarantee the accuracy, timeliness, or completeness of the data.

The code is provided "AS IS" without warranty of any kind. There may be errors, bugs, or glitches in the logic that could result in incorrect signals or financial loss.

**6. LIMITATION OF LIABILITY**

**IN NO EVENT SHALL THE AUTHORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SYSTEM, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.**
