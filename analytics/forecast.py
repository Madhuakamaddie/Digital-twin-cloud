import pandas as pd
from fbprophet import Prophet
import sqlite3

# Load data
conn = sqlite3.connect("../backend/metrics.db")
df = pd.read_sql("SELECT timestamp, requests FROM metrics WHERE service_id='orders'", conn)

# Prepare data for Prophet
df = df.rename(columns={"timestamp": "ds", "requests": "y"})
df["ds"] = pd.to_datetime(df["ds"], unit="ms")

# Train Prophet
model = Prophet()
model.fit(df)

future = model.make_future_dataframe(periods=10, freq="min")
forecast = model.predict(future)

print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail())
