import yfinance as yf
import pandas as pd
from pathlib import Path

# Parameters
ticker = "SPY"
period = "15mo"  # last 15 months
interval = "1d"

# Fetch data with auto-adjust so prices reflect dividends/splits
data = yf.download(ticker, period=period, interval=interval, auto_adjust=True)

# yfinance returns Date as index, and columns like: Open, High, Low, Close, Volume

# Show raw data straight from Yahoo
print("\nRaw data (first 5 rows):")
print(data.head())

# --- Handle multi-index columns if present ---
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)  # keep only column names, drop ticker level

# Clean data with pandas
out = (
        data.rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )
        .reset_index()
        .rename(columns={"Date": "date"})
        .loc[:, ["date", "open", "high", "low", "close", "volume"]]
    )

# Save to file
Path("data").mkdir(exist_ok=True)

all_path = Path("data") / f"{ticker}_15mo.csv"
ins_path = Path("data") / f"{ticker}_in_sample.csv"
oos_path = Path("data") / f"{ticker}_out_sample.csv"

out.to_csv(all_path, index=False)

# Split ~12mo IS / ~3mo OOS using pandas slicing
insample = out.iloc[:-63]
outsample = out.iloc[-63:]
insample.to_csv(ins_path, index=False)
outsample.to_csv(oos_path, index=False)

print(f"\nSaved {len(out):,} total rows")
print(f"In-sample rows: {len(insample)} → {ins_path}")
print(f"Out-of-sample rows: {len(outsample)} → {oos_path}")

# --- Verify by reading back with pandas ---
print("\nPreview of saved CSVs:")
print(f"\nAll data:\n{pd.read_csv(all_path).head()}")
print(f"\nIn-sample:\n{pd.read_csv(ins_path).head()}")
print(f"\nOut-of-sample:\n{pd.read_csv(oos_path).head()}")
