from datetime import datetime, timedelta
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

# Load keys from .env
load_dotenv()
API_KEY = os.getenv("ALPACA_API_KEY")
API_SECRET = os.getenv("ALPACA_API_SECRET")

# Initialize the market data client (no need for base_url here)
data_client = StockHistoricalDataClient(API_KEY, API_SECRET)

# Date range
end = pd.Timestamp.today(tz="UTC").normalize()
start = end - pd.DateOffset(months=15)

# Define the request (last 5 days of SPY daily bars)
request_params = StockBarsRequest(
    symbol_or_symbols=["SPY"],
    timeframe=TimeFrame.Day,
    start=start.to_pydatetime(),
    end=end.to_pydatetime(),
    adjustment='all',
)

# Fetch the bars
bars = data_client.get_stock_bars(request_params)

# JSON --> DataFrame
df = bars.df.reset_index().rename(columns={"timestamp": "date"})
df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
df = df.loc[:, ["date", "open", "high", "low", "close", "volume"]]

# Print the raw response so you can inspect its format
bar_list = bars.data["SPY"]
print("\nFirst Bar:", bar_list[0])
print("Last Bar:", bar_list[-1])
print(df.head())

# Save into data/
Path("data").mkdir(exist_ok=True)
all_path = Path("data") / f"SPY_15mo.csv"
is_path = Path("data") / f"SPY_in_sample.csv"
os_path = Path("data") / f"SPY_out_sample.csv"

df.to_csv(all_path, index=False)

# Split Data
cutoff = df["date"].min() + pd.DateOffset(months=12)
df[df["date"] < cutoff].to_csv(is_path, index=False)
df[df["date"] >= cutoff].to_csv(os_path, index=False)

# Print to confirm csv data
print("\nPreview of saved CSVs:")
print("\nAll data:\n", pd.read_csv(all_path).head())
print("\nIn-sample:\n", pd.read_csv(is_path).head())
print("\nOut-of-sample:\n", pd.read_csv(os_path).head())

