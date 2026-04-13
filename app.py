import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load model
model = joblib.load("models/model.pkl")

st.set_page_config(page_title="Cyber Threat Detection", layout="wide")

st.title("🔐 AI-Powered Cybersecurity Threat Detection System")

# Upload file
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    st.subheader("📊 Dataset Preview")
    st.dataframe(data.head())

    # Clean column names
    data.columns = data.columns.str.strip().str.replace(" ", "_")

    if 'label' in data.columns:
        data = data.drop("label", axis=1)

    # Predictions
    predictions = model.predict(data)

    data['Prediction'] = predictions

    st.subheader("📋 Result Table")
    st.dataframe(data.head())

    # Count values
    attack_count = sum(predictions)
    normal_count = len(predictions) - attack_count

    # 🚨 ALERT BANNER
    if attack_count > normal_count:
        st.error(f"🚨 High Threat Detected! {attack_count} attacks found!")
    else:
        st.success("✅ System Mostly Safe")

    # 📊 METRICS
    col1, col2 = st.columns(2)
    col1.metric("⚠️ Attacks Detected", attack_count)
    col2.metric("✅ Normal Traffic", normal_count)

    # 📊 PIE CHART
    st.subheader("📊 Attack Distribution")

    fig1, ax1 = plt.subplots()
    ax1.pie([attack_count, normal_count],
            labels=["Attacks", "Normal"],
            autopct='%1.1f%%')
    st.pyplot(fig1)

    # 📈 BAR CHART
    st.subheader("📈 Traffic Comparison")

    fig2, ax2 = plt.subplots()
    ax2.bar(["Attacks", "Normal"], [attack_count, normal_count])
    st.pyplot(fig2)

    # 🎯 ACCURACY DISPLAY (approx)
    total = attack_count + normal_count
    accuracy = (normal_count / total) * 100

    st.subheader("🎯 Model Insight")
    st.write(f"Approx Safe Traffic Percentage: {accuracy:.2f}%")