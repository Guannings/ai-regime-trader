import os
import smtplib
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

try:
    # Only needed to read a local .env file. On GitHub the two values come
    # from the repository's secrets and this package is not required.
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def send_daily_alert(signal, confidence, price, image_path, app_link, date=None):
    """
    Email the signal from EMAIL_USER to itself, through Gmail. `date` is the
    last completed day the signal is based on; it goes into the subject, so a
    signal built on stale prices cannot pass for today's.

    Raises if the two settings are missing or the mail server refuses, so the
    caller cannot mistake a message that was never sent for one that was.
    """
    sender = os.getenv("EMAIL_USER")
    password = os.getenv("EMAIL_PASS")
    receiver = sender  # Send to yourself
    if not sender or not password:
        raise RuntimeError(
            "EMAIL_USER and EMAIL_PASS are not set. Locally, put them in a file named "
            ".env next to this script. On GitHub, add them as repository secrets.")

    msg = MIMEMultipart()
    msg['From'] = sender
    msg['To'] = receiver
    msg['Subject'] = f"🤖 AI Crypto Alert: {signal} ({confidence}%)" + (
        f", close of {date}" if date else "")

    body = f"""
    <html>
      <body>
        <h2>AI Crypto Regime Detector Update</h2>
        <p><b>Signal:</b> {signal}</p>
        <p><b>Based on the close of:</b> {date or "the last completed day"}</p>
        <p><b>Confidence:</b> {confidence}%</p>
        <p><b>BTC Price (last completed day):</b> ${price:,.2f}</p>
        <br>
        <p>See full details here: <a href="{app_link}">Open Dashboard</a></p>
        <br>
        <p><i>This is an automated message from your Python Bot.</i></p>
      </body>
    </html>
    """
    msg.attach(MIMEText(body, 'html'))

    if image_path and os.path.exists(image_path):
        with open(image_path, 'rb') as f:
            msg.attach(MIMEImage(f.read(), name=os.path.basename(image_path)))

    try:
        with smtplib.SMTP('smtp.gmail.com', 587, timeout=60) as server:
            server.starttls()
            server.login(sender, password)
            server.sendmail(sender, receiver, msg.as_string())
    except smtplib.SMTPException as error:
        # The server's own message can quote the address, and the log of a public
        # repository is public: pass on the kind of refusal, not its text.
        raise RuntimeError(
            f"The mail server refused the message ({type(error).__name__}).") from None
    print("📧 Email sent.")  # the address is not printed either
