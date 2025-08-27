import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import joblib

# Load dataset
df = pd.read_csv("smart_meter_data.csv")
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df = df.sort_values('Timestamp').reset_index(drop=True)

# ✅ Correct label mapping (from your dataset)
df['Anomaly_Label'] = df['Anomaly_Label'].map({'Normal': 0, 'Abnormal': 1}).astype(int)

# Feature Engineering
eps = 1e-9
df['hour'] = df['Timestamp'].dt.hour
df['day_of_week'] = df['Timestamp'].dt.dayofweek
df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

# Cyclical encoding
df['sin_hour'] = np.sin(2 * np.pi * df['hour'] / 24)
df['cos_hour'] = np.cos(2 * np.pi * df['hour'] / 24)
df['sin_dow'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
df['cos_dow'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

# Lag features
lags = [1, 24]
for lag in lags:
    df[f'lag_{lag}'] = df['Electricity_Consumed'].shift(lag)

# Rolling statistics
windows = [3, 24]
for w in windows:
    df[f'roll_{w}_mean'] = df['Electricity_Consumed'].rolling(w, min_periods=1).mean()
    df[f'roll_{w}_std'] = df['Electricity_Consumed'].rolling(w, min_periods=1).std().fillna(0)

# Difference features
df['diff_1'] = df['Electricity_Consumed'] - df['lag_1']
df['pct_change_1'] = df['diff_1'] / (df['lag_1'] + eps)

# Relative consumption
df['kwh_div_avgpast'] = df['Electricity_Consumed'] / (df['Avg_Past_Consumption'] + eps)
df['kwh_minus_avgpast'] = df['Electricity_Consumed'] - df['Avg_Past_Consumption']

# Drop NaNs from lag/rolling
df = df.dropna().reset_index(drop=True)

# Features and target
features = [
    'Electricity_Consumed', 'Avg_Past_Consumption', 'Temperature', 'Humidity',
    'hour', 'day_of_week', 'is_weekend',
    'lag_1', 'lag_24',
    'roll_3_mean', 'roll_3_std', 'roll_24_mean', 'roll_24_std',
    'diff_1', 'pct_change_1',
    'kwh_div_avgpast', 'kwh_minus_avgpast'
]
X = df[features]
y = df['Anomaly_Label']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, shuffle=False
)
# GridSearch for best params

param_grid = {
    'C': [0.1, 1, 10],
    'gamma': [0.001, 0.01, 0.1, 'scale']
}
grid = GridSearchCV(
    SVC(kernel='rbf', class_weight='balanced'),
    param_grid,
    cv=3,
    scoring="f1"
)
grid.fit(X_train, y_train)

print("✅ Best Parameters:", grid.best_params_)

# Final model
svm_model = grid.best_estimator_
svm_model.fit(X_train, y_train)

# Predictions & Evaluation (Test set)
y_pred = svm_model.predict(X_test)
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))

# Detect anomalies across the FULL dataset
df['Predicted_Label'] = svm_model.predict(X_scaled)

# Plot anomalies in full dataset (time series)
plt.figure(figsize=(16, 6))
plt.plot(df['Timestamp'], df['Electricity_Consumed'], label='Electricity Usage', color='blue')
plt.scatter(
    df[df['Predicted_Label'] == 1]['Timestamp'],
    df[df['Predicted_Label'] == 1]['Electricity_Consumed'],
    color='red', marker='x', s=60, label='Predicted Anomaly'
)
plt.title('Electricity Usage with Predicted Anomalies (Full Dataset)', fontsize=14)
plt.xlabel('Timestamp')
plt.ylabel('Electricity Consumed (kWh)')
plt.xticks(rotation=45)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Bar chart: Actual vs Predicted (Full dataset)
plt.figure(figsize=(6, 4))
actual_counts = df['Anomaly_Label'].value_counts().sort_index()
pred_counts = df['Predicted_Label'].value_counts().sort_index()

bar_data = pd.DataFrame({
    'Actual': actual_counts,
    'Predicted': pred_counts
}).fillna(0)

bar_data.plot(kind='bar', figsize=(6, 4))
plt.title("Actual vs Predicted Counts (0=Normal, 1=Abnormal)")
plt.xlabel("Class")
plt.ylabel("Count")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()

#Bar chart: Count of Normal vs Anomaly (Predicted only)
# Count occurrences
counts = pd.Series(y_pred).value_counts().sort_index()

# Plot
plt.figure(figsize=(6, 4))
plt.bar(
    ['Normal', 'Anomaly'],
    [counts.get(0, 0), counts.get(1, 0)],
    color=['blue', 'red']
)
plt.title("Predicted Class Counts")
plt.xlabel("Class")
plt.ylabel("Count")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()

# Save model & scaler
joblib.dump(svm_model, "svm_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\n✅ Model and scaler saved successfully as svm_model.pkl and scaler.pkl")
