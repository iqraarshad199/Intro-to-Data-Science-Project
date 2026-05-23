# utils/notifications.py
import smtplib
from email.mime.text import MIMEText

def send_email_alert(to_email, subject, message):
    """
    Sends an email alert.
    """
    sender_email = "rajucagatay1990@gmail.com"      # Your Gmail
    sender_password = "dixr suii uqeh wvyx"      # Use Gmail App Password
    
    msg = MIMEText(message)
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = to_email

    # Connect to Gmail SMTP server
    server = smtplib.SMTP("smtp.gmail.com", 587)
    server.starttls()
    server.login(sender_email, sender_password)
    server.send_message(msg)
    server.quit()