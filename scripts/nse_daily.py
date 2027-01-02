"""Adds the newest trading day(s) from NSE's own daily file when Yahoo does not have them yet (used by breadth.py).

Same source and safety check as update.py: a stock's bar is added only when NSE's previous close matches Yahoo's last
close within 0.5%. Holidays have no file and are skipped. Nothing is saved to disk."""
import workdir  # noqa: F401  (must stay first: makes data/ the working folder)
import datetime
import io
import time

import numpy as np
import pandas as pd
import requests

MAX_MOVE_PCT = 0.5
LOOK_BACK = 4            # how many weekdays, ending on the newest saved day, are checked
NEED_SHARE = 0.90        # a day counts as missing when fewer than this share of stocks have it
COLS = ["PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE", "TTL_TRD_QNTY"]


def fetch_day(day):
    url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{day:%d%m%Y}.csv"
    session = requests.Session()
    session.headers.update({
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
        "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9", "Referer": "https://www.nseindia.com/"})
    try:
        session.get("https://www.nseindia.com", timeout=20)
    except Exception:
        pass
    for _ in range(3):
        try:
            reply = session.get(url, timeout=40)
            if reply.status_code == 404:
                return None
            if reply.status_code == 200 and len(reply.content) > 10000:
                table = pd.read_csv(io.StringIO(reply.text), skipinitialspace=True, index_col=False)
                table.columns = [str(c).strip().upper() for c in table.columns]
                if {"SYMBOL", "SERIES", "DATE1", *COLS}.issubset(table.columns):
                    return table
                return None
        except Exception as error:
            print("NSE file request failed:", error)
        time.sleep(5)
    return None


def add_day(prices, day, table):
    """prices: {'SYM.NS': frame}. Adds the bar for `day` to every stock that lacks it. Returns how many."""
    for col in ("SYMBOL", "SERIES"):
        table[col] = table[col].astype(str).str.strip().str.upper()
    dates = pd.to_datetime(table["DATE1"].astype(str).str.strip(), format="%d-%b-%Y", errors="coerce")
    table = table[table["SERIES"].isin(["EQ", "BE", "BZ"]) & (dates == day)].copy()
    for col in COLS:
        table[col] = pd.to_numeric(table[col], errors="coerce")
    table["PRI"] = table["SERIES"].map({"EQ": 0, "BE": 1, "BZ": 2})
    table = table.sort_values("PRI").drop_duplicates("SYMBOL").set_index("SYMBOL")
    added = 0
    for code, df in list(prices.items()):
        sym = code[:-3]
        if day in df.index or sym not in table.index or df.index.max() > day:
            continue
        r = table.loc[sym]
        last_close = float(df["Close"].iloc[-1])
        values = [r[c] for c in COLS]
        if not all(np.isfinite(v) for v in values) or min(values[:5]) <= 0 or last_close <= 0 \
                or abs(r["PREV_CLOSE"] / last_close - 1) * 100 > MAX_MOVE_PCT:
            continue
        row = {c: np.nan for c in df.columns}
        row.update({"Open": r["OPEN_PRICE"], "High": r["HIGH_PRICE"], "Low": r["LOW_PRICE"],
                    "Close": r["CLOSE_PRICE"], "Volume": r["TTL_TRD_QNTY"]})
        prices[code] = pd.concat([df, pd.DataFrame(row, index=[day])])
        added += 1
    return added


def fill_missing_days(prices):
    """Checks the last few weekdays up to the day update.py saved (last_run.csv), oldest first."""
    newest = pd.Timestamp(pd.read_csv("last_run.csv")["Data as of"].iloc[0])
    days = []
    day = newest
    while len(days) < LOOK_BACK:
        if day.weekday() < 5:
            days.append(day)
        day -= datetime.timedelta(days=1)
    for day in reversed(days):
        have = sum(1 for df in prices.values() if day in df.index)
        if have >= NEED_SHARE * max(len(prices), 1):
            continue
        table = fetch_day(day)
        if table is None:
            print(f"{day.date()}: no NSE file (holiday or not ready); {have} stocks have a price")
            continue
        print(f"{day.date()}: Yahoo had {have} stocks; added {add_day(prices, day, table)} from NSE's file")
