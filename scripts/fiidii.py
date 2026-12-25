# Saves the latest FII/FPI and DII cash-market figures (Rs crore) from NSE
# into fiidii_history.csv, one row per trading day.
#
# Source: NSE's own website data feed (unofficial for this use; NSE can change it or
# block cloud servers at any time). NSE gives only the latest day, so the history grows
# by one row each successful night. Older days can be added through fiidii_seed.csv
# (same columns as fiidii_history.csv).
import workdir  # noqa: F401  (must stay first: makes data/ the working folder)
import os
import sys
import time

import pandas as pd
import requests

HISTORY_FILE = "fiidii_history.csv"
SEED_FILE = "fiidii_seed.csv"
KEEP_DAYS = 400
COLS = ["Date", "FII Buy", "FII Sell", "FII Net", "DII Buy", "DII Sell", "DII Net"]
HOME = "https://www.nseindia.com"
API = "https://www.nseindia.com/api/fiidiiTradeReact"
HEADERS = {
    "user-agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "accept": "application/json, text/plain, */*",
    "accept-language": "en-US,en;q=0.9",
    "referer": "https://www.nseindia.com/reports/fii-dii",
}


def to_number(value):
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def parse_feed(records):
    """Turn NSE's list of records into one row {Date, FII Buy, ...}. None if not understood."""
    row = {}
    for rec in records if isinstance(records, list) else []:
        if not isinstance(rec, dict):
            continue
        low = {str(k).lower(): v for k, v in rec.items()}
        cat = str(low.get("category", "")).upper()
        if "FII" in cat or "FPI" in cat:
            who = "FII"
        elif "DII" in cat:
            who = "DII"
        else:
            continue
        day = pd.to_datetime(low.get("date"), format="%d-%b-%Y", errors="coerce")
        if pd.isna(day):
            day = pd.to_datetime(low.get("date"), dayfirst=True, errors="coerce")
        buy = to_number(low.get("buyvalue"))
        sell = to_number(low.get("sellvalue"))
        net = to_number(low.get("netvalue"))
        if pd.isna(day) or buy is None or sell is None:
            continue
        if net is None:
            net = buy - sell
        row["Date"] = day.date().isoformat()
        row[f"{who} Buy"], row[f"{who} Sell"], row[f"{who} Net"] = buy, sell, round(net, 2)
    return row if all(c in row for c in COLS) else None


def fetch_latest():
    last_error = "no attempt"
    for attempt in range(1, 4):
        try:
            s = requests.Session()
            s.headers.update(HEADERS)
            s.get(HOME, timeout=20)
            time.sleep(1)
            r = s.get(API, timeout=20)
            r.raise_for_status()
            row = parse_feed(r.json())
            if row:
                return row
            last_error = "NSE replied, but the FII/DII fields were not as expected"
        except Exception as error:   # network errors, blocks, bad JSON
            last_error = f"{type(error).__name__}: {error}"
        print(f"Attempt {attempt} failed: {last_error}")
        time.sleep(5 * attempt)
    raise RuntimeError(last_error)


def read_rows(path):
    if not os.path.exists(path):
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(path)
    for col in COLS:
        if col not in df.columns:
            df[col] = pd.NA
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.date.astype("string")
    return df[COLS].dropna(subset=["Date"])


def main():
    history = read_rows(HISTORY_FILE)
    seed = read_rows(SEED_FILE)
    if len(seed):
        add = seed[~seed["Date"].isin(history["Date"])]
        history = pd.concat([history, add], ignore_index=True)
        print(f"Seed file: {len(add)} older days added")

    failed = None
    try:
        row = fetch_latest()
        history = history[history["Date"] != row["Date"]]
        history = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
        print(f"NSE: {row['Date']}  FII net {row['FII Net']}  DII net {row['DII Net']} (Rs crore)")
    except Exception as error:
        failed = error

    history = history.sort_values("Date").tail(KEEP_DAYS)
    if len(history):
        history[COLS].to_csv(HISTORY_FILE, index=False)
    print(f"FII/DII history rows: {len(history)}")
    if failed is not None:
        print("Could not get today's FII/DII figures:", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()
