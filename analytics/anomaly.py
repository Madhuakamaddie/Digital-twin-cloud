import pandas as pd
import sqlite3
from sklearn.ensemble import IsolationForest

# Connect to backend DB
conn = sqlite3.connect("../backend/metrics.db")

# Load metrics for 'payments' service
df = pd.read_sql("SELECT timestamp, latency FROM metrics WHERE service_id='payments'", conn)

# Fit anomaly detector
model = IsolationForest(contamination=0.05, random_state=42)
df["anomaly"] = model.fit_predict(df[["latency"]])

# -1 indicates anomaly, 1 is normal
anomalies = df[df["anomaly"] == -1]

print("Recent anomalies:")
print(anomalies.tail(10))
