import workdir  # noqa: F401  (must stay first: makes data/ the working folder)
import datetime
import time

import numpy as np
import pandas as pd
import yfinance as yf

CHUNK = 100
BREADTH_DAYS = 63                       # about three months of trading days
START = (datetime.date.today() - datetime.timedelta(days=800)).isoformat()   # long enough for the weekend verdict history (quadrant.py)

meta = pd.read_csv("stocks.csv")
meta.columns = [c.strip() for c in meta.columns]
symbols = meta["Symbol"].astype(str).str.strip().str.upper().drop_duplicates().tolist()
codes = [s + ".NS" for s in symbols if s and s != "NAN"]


def clean(df):
    df = df.copy()
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    return df.dropna(subset=["Close"])


prices = {}
for start in range(0, len(codes), CHUNK):
    batch = codes[start:start + CHUNK]
    print(f"Downloading {start + 1} to {start + len(batch)} of {len(codes)}")
    try:
        raw = yf.download(batch, start=START, interval="1d", auto_adjust=True,
                          group_by="ticker", threads=True, progress=False)
    except Exception as error:
        print("Batch failed:", error)
        continue
    for code in batch:
        try:
            df = clean(raw[code])
            if len(df) > 0:
                prices[code] = df
        except Exception:
            pass
    time.sleep(2)

for code in codes:
    if code in prices:
        continue
    time.sleep(1)
    try:
        df = clean(yf.Ticker(code).history(start=START, auto_adjust=True))
        if len(df) > 0:
            prices[code] = df
    except Exception:
        pass

print(f"Price data found for {len(prices)} of {len(codes)} stocks")

# Yahoo is often late with the newest day: take it from NSE's own daily file, so the chart reaches the same day as the tables
try:
    import nse_daily
    nse_daily.fill_missing_days(prices)
except Exception as error:
    print("NSE backup for the newest day failed (ignored):", repr(error))

# Trading days where at least half the stocks traded
counts = {}
for df in prices.values():
    for ts in df.index:
        counts[ts] = counts.get(ts, 0) + 1
enough = 0.5 * len(prices)
good = sorted(ts for ts, n in counts.items() if n >= enough)
if not good:
    raise SystemExit("No price data. Check the Actions log.")
breadth_dates = good[-BREADTH_DAYS:]

cols50, cols200 = {}, {}
for code, df in prices.items():
    close = df["Close"].astype(float)
    c = close.reindex(breadth_dates)
    m50 = close.rolling(50, min_periods=50).mean().reindex(breadth_dates)
    m200 = close.rolling(200, min_periods=200).mean().reindex(breadth_dates)
    cols50[code] = (c > m50).astype(float).where(c.notna() & m50.notna())
    cols200[code] = (c > m200).astype(float).where(c.notna() & m200.notna())

a50 = pd.DataFrame(cols50).reindex(breadth_dates)
a200 = pd.DataFrame(cols200).reindex(breadth_dates)

out = pd.DataFrame({
    "Date": [pd.Timestamp(d).date().isoformat() for d in breadth_dates],
    "Stocks counted": a200.notna().sum(axis=1).values,
    "% Above 50 DMA": (a50.mean(axis=1) * 100).round(1).values,
    "% Above 200 DMA": (a200.mean(axis=1) * 100).round(1).values,
})
out.to_csv("breadth_history.csv", index=False)
print("Breadth rows saved:", len(out))
print("Latest % above 50 DMA:", out["% Above 50 DMA"].iloc[-1])
print("Latest % above 200 DMA:", out["% Above 200 DMA"].iloc[-1])

# Weekend market verdict (Bias, Trend, Swing, Breadth). Separate files; a failure here never touches the files above.
try:
    import quadrant
    quadrant.build(prices, good)
except Exception as error:
    print("Market verdict step failed (breadth files above are fine):", repr(error))
