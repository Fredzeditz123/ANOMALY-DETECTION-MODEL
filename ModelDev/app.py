import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import base64
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# PAGE CONFIG
st.set_page_config(page_title="Energy Usage Anomaly Detector", page_icon="⚡", layout="wide")

# HEADER
st.markdown("<h1 style='text-align: center; color: #4CAF50;'>⚡ Energy Usage Anomaly Detection (SVM)</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Upload your CSV file to detect anomalies in building electricity usage</p>", unsafe_allow_html=True)
st.write("---")

# LOAD PRETRAINED MODEL + SCALER
svm_model = joblib.load("svm_model.pkl")   # <-- your trained SVM
scaler = joblib.load("scaler.pkl")        # <-- trained StandardScaler

# FILE UPLOAD
uploaded_file = st.file_uploader("📂 Upload your Smart Meter CSV file", type=["csv"])

if uploaded_file is not None:
    # Load dataset
    df = pd.read_csv(uploaded_file)
    st.success("✅ File uploaded successfully!")

    # Check required columns
    required_columns = ['Timestamp', 'Electricity_Consumed', 'Avg_Past_Consumption', 'Temperature', 'Humidity']
    if not all(col in df.columns for col in required_columns):
        st.error(f"❌ Missing columns! Your CSV must include: {', '.join(required_columns)}")
    else:
        # Convert timestamp
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        df = df.sort_values('Timestamp').reset_index(drop=True)

        # Encode label (force consistent mapping)
        has_ground_truth = False
        if 'Anomaly_Label' in df.columns:
            df['Anomaly_Label'] = df['Anomaly_Label'].map({"Normal": 0, "Anomaly": 1})
            has_ground_truth = True
        
        #FEATURE EXTRACTION (must match training)
        eps = 1e-9
        df['hour'] = df['Timestamp'].dt.hour
        df['day_of_week'] = df['Timestamp'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

        # Lags
        df['lag_1'] = df['Electricity_Consumed'].shift(1)
        df['lag_24'] = df['Electricity_Consumed'].shift(24)

        # Rolling stats
        df['roll_3_mean'] = df['Electricity_Consumed'].rolling(3, min_periods=1).mean()
        df['roll_3_std'] = df['Electricity_Consumed'].rolling(3, min_periods=1).std().fillna(0)
        df['roll_24_mean'] = df['Electricity_Consumed'].rolling(24, min_periods=1).mean()
        df['roll_24_std'] = df['Electricity_Consumed'].rolling(24, min_periods=1).std().fillna(0)

        # Differences
        df['diff_1'] = df['Electricity_Consumed'] - df['lag_1']
        df['pct_change_1'] = df['diff_1'] / (df['lag_1'] + eps)

        # Relative consumption
        df['kwh_div_avgpast'] = df['Electricity_Consumed'] / (df['Avg_Past_Consumption'] + eps)
        df['kwh_minus_avgpast'] = df['Electricity_Consumed'] - df['Avg_Past_Consumption']

        # Drop NaNs from shifts
        df = df.dropna().reset_index(drop=True)

        # ✅ Must match training features
        features = [
            'Electricity_Consumed', 'Avg_Past_Consumption', 'Temperature', 'Humidity',
            'hour', 'day_of_week', 'is_weekend',
            'lag_1', 'lag_24',
            'roll_3_mean', 'roll_3_std', 'roll_24_mean', 'roll_24_std',
            'diff_1', 'pct_change_1',
            'kwh_div_avgpast', 'kwh_minus_avgpast'
        ]

        X = df[features]
        X_scaled = scaler.transform(X)   # ✅ use trained scaler

        # PREDICT with pretrained SVM
        df['Predicted_Label'] = svm_model.predict(X_scaled)
        df['Prediction'] = df['Predicted_Label'].map({0: "Normal", 1: "Anomaly"})

        # SHOW ANOMALIES
        st.write("### 📋 All Detected Anomalies in Dataset")
        anomalies_only = df[df['Predicted_Label'] == 1]
        if anomalies_only.empty:
            st.info("🎉 No anomalies were detected in this dataset.")
        else:
            st.dataframe(anomalies_only[['Timestamp', 'Electricity_Consumed', 'Prediction']])
            st.write(f"🔴 Total anomalies detected: **{len(anomalies_only)}**")

        # MODEL EVALUATION
        if has_ground_truth:
            st.write("### 📈 Model Evaluation Metrics")
            y_true = df['Anomaly_Label']
            y_pred = df['Predicted_Label']

            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            st.markdown(f"""
            - **Accuracy:** {accuracy:.2f}  
            - **Precision:** {precision:.2f}  
            - **Recall:** {recall:.2f}  
            - **F1 Score:** {f1:.2f}  
            """)

            # Detailed classification report
            st.text("Classification Report:")
            st.text(classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"]))

        # PLOTS
        st.write("### 📊 Anomaly Detection Results")
        fig, ax = plt.subplots(figsize=(12, 5))
        normal = df[df['Predicted_Label'] == 0]
        anomalies = df[df['Predicted_Label'] == 1]
        ax.scatter(normal['Timestamp'], normal['Electricity_Consumed'], color="blue", s=15, label="Normal")
        ax.scatter(anomalies['Timestamp'], anomalies['Electricity_Consumed'], color="red", s=25, label="Anomaly", marker='x')
        ax.set_title("Electricity Usage with Detected Anomalies")
        ax.set_xlabel("Time")
        ax.set_ylabel("kWh")
        ax.legend()
        st.pyplot(fig)

        # Bar chart (Normal vs Anomaly)
        st.write("### 🔍 Normal vs Anomaly Count")
        counts = df['Predicted_Label'].value_counts().reindex([0, 1], fill_value=0)
        labels = ["Normal", "Anomaly"]
        colors = ["blue", "red"]

        fig, ax = plt.subplots()
        ax.bar(labels, counts, color=colors)
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        ax.set_title("Normal vs Anomaly Count")
        st.pyplot(fig)

        # Summary text
        total = len(df)
        normal_count = counts[0]
        anomaly_count = counts[1]
        st.write(f"✅ Out of **{total}** records, **{normal_count}** are Normal and **{anomaly_count}** are Anomalies.")

        # DOWNLOAD RESULTS
        st.write("### 💾 Download Predictions")
        csv = df.to_csv(index=False).encode()
        b64 = base64.b64encode(csv).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="anomaly_predictions.csv">📥 Download CSV with Predictions</a>'
        st.markdown(href, unsafe_allow_html=True)

else:
    st.info("👆 Please upload a CSV file to start anomaly detection.")
