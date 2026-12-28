"""
The daily signal without the dashboard: download prices, work out what the
rules say after the last completed day, and email it.

Needs EMAIL_USER and EMAIL_PASS in the environment (GitHub: repository
secrets; locally: a .env file next to this script).

If the prices cannot be downloaded, if yesterday's BTC price is not there yet
or the VIX has not been updated for days, or if the email cannot be sent, the
script stops with an error, so a
scheduled run that delivered nothing useful shows up as failed. (Until
December 2026 such a run was reported as a success.)
"""

import os
import tempfile

import matplotlib

matplotlib.use('Agg')  # Prevent window pop-ups
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

import regime  # noqa: E402

APP_LINK = "https://ai-regime-trader-dl-01-3-7-2-1.streamlit.app"


def top_features(model, feature_names, count=5):
    """The features the model leans on most, largest first."""
    feature_imp = pd.DataFrame({'Value': model.feature_importances_, 'Feature': feature_names})
    return feature_imp.sort_values(by="Value", ascending=False).head(count)


def save_importance_plot(model, feature_names, folder, filename="reasoning_chart.png"):
    """Generates the 'Why' chart and saves it as an image in `folder`."""
    top_5 = top_features(model, feature_names)

    plt.figure(figsize=(10, 4))
    sns.barplot(x="Feature", y="Value", hue="Feature", data=top_5,
                order=top_5['Feature'], palette="viridis", legend=False)
    plt.title("Factors Driving Today's Signal")
    plt.ylabel("Influence Score")
    plt.tight_layout()
    path = os.path.join(folder, filename)
    plt.savefig(path)
    plt.close()
    return path


def main():
    print("📡 Downloading Data...")
    # Today's bar is still moving. The rules were tested on finished days, so leave it out.
    btc = regime.completed_days(regime.download(regime.TICKERS["BTC"]))
    vix = regime.completed_days(regime.download(regime.TICKERS["VIX"]))
    data = regime.prepare(btc, vix)

    # Yahoo sometimes posts a finished day a few hours late. A signal built on older
    # prices is not today's signal, so the run fails rather than send it.
    yesterday = regime.utc_today() - pd.Timedelta(days=1)
    if data.index[-1] < yesterday:
        raise RuntimeError(f"Yahoo's last completed day is {data.index[-1]:%Y-%m-%d}; "
                           f"the prices of {yesterday:%Y-%m-%d} are not there yet.")

    # The VIX is closed at weekends and on holidays, never for as long as this.
    if vix.index[-1] < yesterday - pd.Timedelta(days=5):
        raise RuntimeError(f"Yahoo's last VIX close is {vix.index[-1]:%Y-%m-%d}: the feed has stopped.")

    signal, model = regime.latest_signal(data)
    print(f"🔮 After the close of {signal['date']}: {signal['signal']} "
          f"({signal['probability'] * 100:.1f}%)")

    from send_email import send_daily_alert
    with tempfile.TemporaryDirectory(prefix="regime_bot_") as folder:   # removed after sending
        send_daily_alert(
            signal=signal["signal"],
            confidence=round(signal["probability"] * 100, 1),
            price=round(signal["price"], 2),
            image_path=save_importance_plot(model, regime.FEATURES, folder),
            app_link=APP_LINK,
            date=signal["date"]
        )
    print("✅ Email sent.")


if __name__ == "__main__":
    main()
