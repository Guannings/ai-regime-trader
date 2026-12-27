"""Downloading and caching prices, the daily bot and the mailer. Nothing is downloaded or sent."""

import email
import os
import runpy
import smtplib
from datetime import datetime, timezone
from email.header import decode_header

import numpy as np
import pandas as pd
import pytest

import regime
import run_bot_headless
import send_email
from conftest import ROOT, made_up_prices


# ------------------------------------------------------------- completed days
def test_utc_today_is_the_utc_date_whatever_the_clock_on_the_wall_says(monkeypatch):
    class Clock:
        """Ten past two in the morning of 4 May in Taipei, which is still 3 May in UTC."""

        @staticmethod
        def now(tz=None):
            if tz is None:
                return datetime(2024, 5, 4, 2, 10)
            assert tz is timezone.utc
            return datetime(2024, 5, 3, 18, 10, tzinfo=timezone.utc)

    monkeypatch.setattr(regime, "datetime", Clock)
    today = regime.utc_today()
    assert today == pd.Timestamp("2024-05-03") and today.tz is None


def test_utc_today_is_midnight_of_the_current_utc_day():
    today = regime.utc_today()
    assert today == pd.Timestamp(datetime.now(timezone.utc).date())
    assert today == today.normalize()


def test_completed_days_drops_today_and_keeps_yesterday(monkeypatch):
    frame = pd.DataFrame({"Close": [1.0, 2.0, 3.0, 4.0]},
                         index=pd.DatetimeIndex([pd.Timestamp("2024-05-01"), pd.Timestamp("2024-05-02"),
                                                 pd.Timestamp("2024-05-03 13:05"),
                                                 pd.Timestamp("2024-05-04")]))
    monkeypatch.setattr(regime, "utc_today", lambda: pd.Timestamp("2024-05-03"))
    assert list(regime.completed_days(frame)["Close"]) == [1.0, 2.0]
    monkeypatch.setattr(regime, "utc_today", lambda: pd.Timestamp("2024-05-04"))
    assert list(regime.completed_days(frame)["Close"]) == [1.0, 2.0, 3.0]
    monkeypatch.setattr(regime, "utc_today", lambda: pd.Timestamp("2024-06-01"))
    assert list(regime.completed_days(frame)["Close"]) == [1.0, 2.0, 3.0, 4.0]


# ------------------------------------------------------------------- download
def yahoo_frame(days, zone="UTC"):
    index = pd.date_range("2024-01-01", periods=days, freq="D", tz=zone)
    return pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": np.arange(days) + 10.0,
                         "Volume": np.arange(days) * 100, "Dividends": 0.0}, index=index)


def test_download_keeps_close_and_volume_and_drops_the_time_zone(monkeypatch):
    import yfinance
    asked = []

    class Ticker:
        def __init__(self, ticker):
            asked.append(ticker)

        def history(self, period):
            assert period == "max"
            return yahoo_frame(5, "America/Chicago")

    monkeypatch.setattr(yfinance, "Ticker", Ticker)
    frame = regime.download("^VIX")
    assert asked == ["^VIX"]
    assert list(frame.columns) == ["Close", "Volume"]
    assert frame.index.tz is None
    assert list(frame.index) == list(pd.date_range("2024-01-01", periods=5, freq="D"))
    assert list(frame["Close"]) == [10.0, 11.0, 12.0, 13.0, 14.0]


def test_download_tries_three_times_and_then_gives_up(monkeypatch):
    import yfinance
    calls = []

    class Ticker:
        def __init__(self, ticker):
            pass

        def history(self, period):
            calls.append(1)
            if len(calls) < 3:
                raise ConnectionError("no network")
            return yahoo_frame(3)

    monkeypatch.setattr(yfinance, "Ticker", Ticker)
    monkeypatch.setattr(regime.time, "sleep", lambda seconds: None)
    assert len(regime.download("BTC-USD")) == 3 and len(calls) == 3

    calls.clear()

    class Empty(Ticker):
        def history(self, period):
            calls.append(1)
            return yahoo_frame(0)

    monkeypatch.setattr(yfinance, "Ticker", Empty)
    with pytest.raises(ValueError, match="no data for BTC-USD"):
        regime.download("BTC-USD")
    assert len(calls) == 3


# ---------------------------------------------------------------------- cache
def counting_fetch(btc, vix):
    calls = []

    def fetch(ticker):
        calls.append(ticker)
        return (btc if ticker == "BTC-USD" else vix).copy()

    return fetch, calls


def test_load_prices_downloads_once_and_reads_back_the_same_numbers(tmp_path, monkeypatch):
    btc, vix = made_up_prices()
    monkeypatch.setattr(regime, "utc_today", lambda: pd.Timestamp("2024-03-01"))
    fetch, calls = counting_fetch(btc, vix)
    first_btc, first_vix = regime.load_prices("2023-06-30", str(tmp_path), fetch)
    assert calls == ["BTC-USD", "^VIX"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["BTC_to_2023-06-30.csv", "VIX_to_2023-06-30.csv"]
    assert first_btc.index[-1] == pd.Timestamp("2023-06-30")       # up to and including the end
    assert first_vix.index[-1] == pd.Timestamp("2023-06-30")
    # the file holds every digit: what is read back is what was downloaded
    assert np.array_equal(first_btc["Close"].values, btc.loc[:"2023-06-30", "Close"].values)
    assert np.array_equal(first_btc["Volume"].values, btc.loc[:"2023-06-30", "Volume"].values)
    assert np.array_equal(first_vix["Close"].values, vix.loc[:"2023-06-30", "Close"].values)

    again_btc, again_vix = regime.load_prices("2023-06-30", str(tmp_path), fetch)
    assert calls == ["BTC-USD", "^VIX"]                             # nothing downloaded again
    pd.testing.assert_frame_equal(again_btc, first_btc)
    pd.testing.assert_frame_equal(again_vix, first_vix)
    assert regime.prepare(again_btc, again_vix).equals(
        regime.prepare(btc[btc.index <= "2023-06-30"], vix[vix.index <= "2023-06-30"]))

    # with one of the two files gone, both are asked for again
    (tmp_path / "VIX_to_2023-06-30.csv").unlink()
    regime.load_prices("2023-06-30", str(tmp_path), fetch)
    assert calls == ["BTC-USD", "^VIX"] * 2
    assert (tmp_path / "VIX_to_2023-06-30.csv").exists()


def test_load_prices_never_goes_past_yesterday(tmp_path, monkeypatch):
    btc, vix = made_up_prices()
    monkeypatch.setattr(regime, "utc_today", lambda: pd.Timestamp("2023-10-10"))
    fetch, _ = counting_fetch(btc, vix)
    for end in (None, "2023-10-10", "2030-01-01"):
        loaded, _ = regime.load_prices(end, str(tmp_path), fetch)
        assert loaded.index[-1] == pd.Timestamp("2023-10-09")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["BTC_to_2023-10-09.csv", "VIX_to_2023-10-09.csv"]


def test_a_day_yahoo_has_not_posted_yet_is_asked_for_again(tmp_path, monkeypatch):
    btc, vix = made_up_prices()
    monkeypatch.setattr(regime, "utc_today", lambda: pd.Timestamp("2023-10-10"))
    late = btc[btc.index != "2023-10-09"]                   # yesterday's bar is missing
    fetch, calls = counting_fetch(late, vix)
    loaded, _ = regime.load_prices(None, str(tmp_path), fetch)
    assert loaded.index[-1] == pd.Timestamp("2023-10-08")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["BTC_to_2023-10-08.csv", "VIX_to_2023-10-08.csv"]

    # an hour later the bar is still missing and Yahoo has revised an old price: the files
    # already kept for 8 October are not written over, so earlier results can be rerun
    revised = late.copy()
    revised.loc["2023-01-05", "Close"] *= 1.01
    fetch, calls = counting_fetch(revised, vix)
    loaded, _ = regime.load_prices(None, str(tmp_path), fetch)
    assert calls == ["BTC-USD", "^VIX"]
    assert loaded.loc["2023-01-05", "Close"] == btc.loc["2023-01-05", "Close"]

    fetch, calls = counting_fetch(btc, vix)                 # later still, the bar is there
    loaded, _ = regime.load_prices(None, str(tmp_path), fetch)
    assert calls == ["BTC-USD", "^VIX"]
    assert loaded.index[-1] == pd.Timestamp("2023-10-09")
    # the earlier files are left as they were
    earlier, _ = regime.load_prices("2023-10-08", str(tmp_path), fetch)
    assert calls == ["BTC-USD", "^VIX"] and earlier.index[-1] == pd.Timestamp("2023-10-08")


# ------------------------------------------------------------------------ bot
@pytest.fixture
def bot(monkeypatch):
    """The bot with Yahoo and the mailer replaced; today's unfinished bar is in the download."""
    btc, vix = made_up_prices()
    monkeypatch.setattr(regime, "download",
                        lambda ticker, attempts=3: (btc if ticker == "BTC-USD" else vix).copy())
    monkeypatch.setattr(regime, "utc_today", lambda: pd.Timestamp("2023-12-31"))
    sent = []

    def fake_mailer(**message):
        # the chart only exists while the message is being sent: note its size now
        sent.append({**message, "chart_bytes": os.path.getsize(message["image_path"])})

    monkeypatch.setattr(send_email, "send_daily_alert", fake_mailer)
    data = regime.prepare(btc[btc.index < "2023-12-31"], vix[vix.index < "2023-12-31"])
    return data, sent


def check_the_message(sent, data):
    signal, model = regime.latest_signal(data)
    assert signal["date"] == "2023-12-30"
    assert len(sent) == 1
    chart, chart_bytes = sent[0].pop("image_path"), sent[0].pop("chart_bytes")
    assert sent == [{"signal": signal["signal"],
                     "confidence": round(signal["probability"] * 100, 1),
                     "price": round(signal["price"], 2),
                     "app_link": "https://ai-regime-trader-dl-01-3-7-2-1.streamlit.app",
                     "date": "2023-12-30"}]
    # the chart is written to a temporary folder, not into the repository, and removed afterwards
    assert os.path.basename(chart) == "reasoning_chart.png" and chart_bytes > 5_000
    assert not os.path.abspath(chart).startswith(str(ROOT))
    assert not os.path.exists(os.path.dirname(chart))
    return signal


def test_the_bot_emails_the_modules_signal_for_the_last_completed_day(bot, capsys):
    data, sent = bot
    run_bot_headless.main()
    signal = check_the_message(sent, data)
    printed = capsys.readouterr().out
    assert "2023-12-30" in printed and signal["signal"] in printed and "Email sent" in printed


def test_the_bot_run_as_a_script_sends_and_fails_loudly(bot, monkeypatch, capsys):
    """What the scheduled job does: `python run_bot_headless.py`."""
    data, sent = bot
    runpy.run_path(str(ROOT / "run_bot_headless.py"), run_name="__main__")
    check_the_message(sent, data)
    assert "Email sent" in capsys.readouterr().out

    def refuse(**message):
        raise RuntimeError("The mail server refused the message (SMTPAuthenticationError).")

    monkeypatch.setattr(send_email, "send_daily_alert", refuse)
    with pytest.raises(RuntimeError, match="refused"):          # an uncaught error: exit code 1
        runpy.run_path(str(ROOT / "run_bot_headless.py"), run_name="__main__")
    assert "Email sent" not in capsys.readouterr().out


def test_the_bot_stops_with_an_error_when_the_email_fails(bot, monkeypatch, capsys):
    def refuse(**message):
        raise smtplib.SMTPAuthenticationError(535, b"refused")

    monkeypatch.setattr(send_email, "send_daily_alert", refuse)
    with pytest.raises(smtplib.SMTPAuthenticationError):
        run_bot_headless.main()
    assert "Email sent" not in capsys.readouterr().out


def test_the_bot_does_not_send_a_signal_built_on_stale_prices(bot, monkeypatch):
    data, sent = bot
    btc, vix = made_up_prices()
    late = btc[btc.index != "2023-12-30"]                   # Yahoo has not posted yesterday yet
    monkeypatch.setattr(regime, "download",
                        lambda ticker, attempts=3: (late if ticker == "BTC-USD" else vix).copy())
    with pytest.raises(RuntimeError, match="2023-12-29.*2023-12-30 are not there yet"):
        run_bot_headless.main()
    assert sent == []
    # two days later a download that still ends on 31 December is stale as well
    monkeypatch.setattr(regime, "utc_today", lambda: pd.Timestamp("2024-01-02"))
    with pytest.raises(RuntimeError, match="2023-12-31.*2024-01-01 are not there yet"):
        run_bot_headless.main()
    assert sent == []
    # and on 1 January, with the bar of 31 December in hand, it is not
    monkeypatch.setattr(regime, "utc_today", lambda: pd.Timestamp("2024-01-01"))
    run_bot_headless.main()
    assert len(sent) == 1 and sent[0]["date"] == "2023-12-31"


def test_the_bot_does_not_send_when_the_vix_has_stopped(bot, monkeypatch):
    data, sent = bot
    btc, vix = made_up_prices()
    # (today, the last VIX close Yahoo returns, whether that is a stopped feed)
    cases = [("2023-12-31", "2023-12-22", True),      # eight days before yesterday
             ("2023-12-31", "2023-12-26", False),
             ("2023-12-28", "2023-12-22", False),     # exactly five days before yesterday: a long weekend
             ("2023-12-28", "2023-12-21", True)]
    for today, last_close, stopped in cases:
        assert pd.Timestamp(last_close) in vix.index
        stale = vix[vix.index <= last_close]
        monkeypatch.setattr(regime, "utc_today", lambda today=today: pd.Timestamp(today))
        monkeypatch.setattr(regime, "download",
                            lambda ticker, attempts=3, stale=stale: (btc if ticker == "BTC-USD" else stale).copy())
        sent.clear()
        if stopped:
            with pytest.raises(RuntimeError, match=f"last VIX close is {last_close}"):
                run_bot_headless.main()
            assert sent == []
        else:
            run_bot_headless.main()
            assert len(sent) == 1


def test_the_bot_stops_with_an_error_when_the_download_fails(bot, monkeypatch):
    data, sent = bot

    def no_network(ticker, attempts=3):
        raise ConnectionError("no network")

    monkeypatch.setattr(regime, "download", no_network)
    with pytest.raises(ConnectionError):
        run_bot_headless.main()
    assert sent == []


def test_the_chart_shows_the_five_features_the_model_leans_on_most(data):
    _, model = regime.latest_signal(data)
    top = run_bot_headless.top_features(model, regime.FEATURES)
    weight = dict(zip(regime.FEATURES, model.feature_importances_))
    assert len(top) == 5 and top["Feature"].is_unique
    assert list(top["Value"]) == [weight[name] for name in top["Feature"]]
    # largest first, and nothing left out weighs more than the smallest one shown
    assert list(top["Value"]) == sorted(weight.values(), reverse=True)[:5]
    assert top["Value"].iloc[0] > top["Value"].iloc[-1]
    left_out = [w for name, w in weight.items() if name not in set(top["Feature"])]
    assert max(left_out) <= top["Value"].iloc[-1]
    assert list(run_bot_headless.top_features(model, regime.FEATURES, count=2)["Value"]) \
        == sorted(weight.values(), reverse=True)[:2]


def test_the_scheduled_job_cannot_pass_without_sending():
    """The workflow must run the script bare: no '|| true', nothing that hides a failure."""
    text = (ROOT / ".github" / "workflows" / "daily_bot.yml").read_text()
    lines = [line.strip() for line in text.splitlines()]
    assert lines[-1] == "python run_bot_headless.py" and lines[-2] == "run: |"
    assert text.count("run_bot_headless.py") == 1
    for hiding in ("|| true", "continue-on-error", "|| echo", "set +e", "; true"):
        assert hiding not in text, hiding
    assert "pip install -r requirements-lock.txt" in text
    assert "timeout-minutes: 15" in text
    assert "EMAIL_USER: ${{ secrets.EMAIL_USER }}" in text
    assert "EMAIL_PASS: ${{ secrets.EMAIL_PASS }}" in text
    tests = (ROOT / ".github" / "workflows" / "tests.yml").read_text()
    assert tests.rstrip().endswith("run: python -m pytest -q")
    assert "|| true" not in tests and "continue-on-error" not in tests
    # the mailer reads python-dotenv if it is there; both lists carry it
    for name in ("requirements.txt", "requirements-lock.txt"):
        assert "python-dotenv" in (ROOT / name).read_text()


# --------------------------------------------------------------------- mailer
class FakeServer:
    log = []

    def __init__(self, host, port, timeout=None):
        FakeServer.log.append(("connect", host, port, timeout))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        FakeServer.log.append(("quit",))
        return False

    def starttls(self):
        FakeServer.log.append(("starttls",))

    def login(self, user, password):
        FakeServer.log.append(("login", user, password))

    def sendmail(self, sender, receiver, text):
        FakeServer.log.append(("sendmail", sender, receiver, text))


@pytest.fixture
def server(monkeypatch):
    FakeServer.log = []
    monkeypatch.setattr(send_email.smtplib, "SMTP", FakeServer)
    return FakeServer


MESSAGE = dict(signal="SELL / CASH", confidence=41.2, price=12345.678, image_path=None,
               app_link="https://example.test/app", date="2024-05-03")


@pytest.mark.parametrize("user, password", [(None, None), ("bot@example.test", None),
                                            (None, "made-up"), ("", "made-up"),
                                            ("bot@example.test", "")])
def test_the_mailer_refuses_to_pretend_when_a_setting_is_missing(server, monkeypatch, user, password):
    for name, value in (("EMAIL_USER", user), ("EMAIL_PASS", password)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match="EMAIL_USER and EMAIL_PASS are not set") as failure:
        send_email.send_daily_alert(**MESSAGE)
    assert server.log == []                                  # no connection was attempted
    assert "example.test" not in str(failure.value) and "made-up" not in str(failure.value)


def test_the_mailer_sends_one_dated_message_to_the_sender(server, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("EMAIL_USER", "bot@example.test")
    monkeypatch.setenv("EMAIL_PASS", "made-up")
    chart = tmp_path / "reasoning_chart.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    send_email.send_daily_alert(**{**MESSAGE, "image_path": str(chart)})

    steps = [entry[0] for entry in server.log]
    assert steps == ["connect", "starttls", "login", "sendmail", "quit"]
    assert server.log[0] == ("connect", "smtp.gmail.com", 587, 60)       # with a time limit
    assert server.log[2] == ("login", "bot@example.test", "made-up")
    _, sender, receiver, text = server.log[3]
    assert sender == receiver == "bot@example.test"
    parsed = email.message_from_string(text)
    subject = "".join(part.decode(charset or "ascii") if isinstance(part, bytes) else part
                      for part, charset in decode_header(parsed["Subject"]))
    assert subject == "🤖 AI Crypto Alert: SELL / CASH (41.2%), close of 2024-05-03"
    assert parsed["From"] == parsed["To"] == "bot@example.test"
    body = parsed.get_payload()[0].get_payload(decode=True).decode()
    assert "<b>Signal:</b> SELL / CASH" in body and "$12,345.68" in body
    assert "<b>Based on the close of:</b> 2024-05-03" in body
    assert "https://example.test/app" in body
    assert parsed.get_payload()[1].get_filename() == "reasoning_chart.png"
    printed = capsys.readouterr().out
    assert "Email sent" in printed and "example.test" not in printed and "made-up" not in printed

    # without a date the subject is as it always was, and the body says what the signal is based on
    server.log.clear()
    send_email.send_daily_alert(**{**MESSAGE, "date": None})
    parsed = email.message_from_string(server.log[3][3])
    subject = "".join(part.decode(charset or "ascii") if isinstance(part, bytes) else part
                      for part, charset in decode_header(parsed["Subject"]))
    assert subject == "🤖 AI Crypto Alert: SELL / CASH (41.2%)"
    assert len(parsed.get_payload()) == 1                    # no chart was given this time
    assert "the last completed day" in parsed.get_payload()[0].get_payload(decode=True).decode()


@pytest.mark.parametrize("refusal", [
    smtplib.SMTPAuthenticationError(535, b"bad login for bot@example.test"),
    smtplib.SMTPSenderRefused(550, b"refused", "bot@example.test"),
    smtplib.SMTPRecipientsRefused({"bot@example.test": (550, b"refused")}),
])
def test_a_refusal_is_passed_on_without_the_address(server, monkeypatch, refusal):
    monkeypatch.setenv("EMAIL_USER", "bot@example.test")
    monkeypatch.setenv("EMAIL_PASS", "made-up")

    def refuse(self, *args):
        raise refusal

    monkeypatch.setattr(FakeServer, "sendmail" if isinstance(refusal, smtplib.SMTPRecipientsRefused)
                        else "login", refuse)
    assert "example.test" in str(refusal)                    # the server's own text names it
    with pytest.raises(RuntimeError) as failure:
        send_email.send_daily_alert(**MESSAGE)
    assert str(failure.value) == f"The mail server refused the message ({type(refusal).__name__})."
    # nothing of the original error travels with it: a traceback would print that too
    assert failure.value.__cause__ is None and failure.value.__suppress_context__
    assert [entry[0] for entry in server.log][-1] == "quit"
    assert "sendmail" not in [entry[0] for entry in server.log] or isinstance(
        refusal, smtplib.SMTPRecipientsRefused) is False
