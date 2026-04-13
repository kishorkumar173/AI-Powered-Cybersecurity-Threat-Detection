def generate_alert(prediction):
    if prediction == 1:
        return "⚠️ ALERT: Cyber Attack Detected!"
    return "✅ Normal Traffic"