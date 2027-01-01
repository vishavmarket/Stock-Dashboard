"""Yearly returns for the frozen past-winner lists.

Input : past_winners.csv (Year, Symbol). The lists never change; new years are added as new rows.
Rule  : gain = last close of the year against last close of the previous year. Prices are Yahoo's
        "Close" (adjusted for splits and bonuses, dividends not added). A stock that first traded during
        the year is measured from its first day's close and marked "Part year".
Output: past_winners_returns.csv. If Yahoo gives nothing for a stock this run, its earlier row is kept.
        A stock with no recent price that is also missing from NSE's lists is marked "Delisted or renamed".
"""
import workdir  # noqa: F401  (must stay first: makes data/ the working folder)
import datetime
import time

import pandas as pd
import yfinance as yf

OUT = "past_winners_returns.csv"
COLS = ["Year", "Symbol", "Status", "Start Date", "Start Price", "End Date", "End Price", "Gain %",
        "Part Year", "Latest Date", "Latest Price", "Since Year End %"]
FIRST_DAY = "2014-12-01"      # early enough for a 2016 list
RECENT_DAYS = 15              # a price within this many days means the stock still trades
CHUNK = 50


def clean(df):
    df = df.dropna(subset=["Close"])
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df["Close"].astype(float)


def download(symbols):
    out = {}
    codes = [s + ".NS" for s in symbols]
    for start in range(0, len(codes), CHUNK):
        batch = codes[start:start + CHUNK]
        try:
            raw = yf.download(batch, start=FIRST_DAY, auto_adjust=False, group_by="ticker",
                              threads=True, progress=False)
        except Exception as error:
            print("Batch failed:", error)
            continue
        for code in batch:
            try:
                close = clean(raw[code])
                if len(close):
                    out[code[:-3]] = close
            except Exception:
                pass
        time.sleep(2)
    for sym in symbols:                      # one at a time for anything missing
        if sym in out:
            continue
        for kwargs in [{"start": FIRST_DAY}, {"period": "max"}, {"period": "5d"}]:
            try:
                close = clean(yf.Ticker(sym + ".NS").history(auto_adjust=False, **kwargs))
            except Exception:
                continue
            if len(close):
                out[sym] = close
                break
        time.sleep(0.5)
    return out


def listed_on_nse():
    """Symbols NSE still lists, from files other nightly jobs save."""
    have = set()
    try:
        have |= set(pd.read_csv("not_in_list.csv", dtype=str)["Symbol"])
    except Exception:
        pass
    try:
        t = pd.read_csv("price_bands.csv", dtype=str).fillna("")
        have |= set(t[t["Price Band"].str.lower().str.contains("band|%", regex=True)
                      & ~t["Price Band"].str.lower().str.contains("not in")]["Symbol"])
    except Exception:
        pass
    return have


def yearly(close, year, today):
    """Return the figures for one stock and year, or None when there is no price in that year."""
    inside = close[close.index.year == year]
    if inside.empty:
        return None
    if len(inside) > 20 and inside.round(2).nunique() <= 2 and round(inside.iloc[-1] / inside.iloc[0], 3) == 1:   # a flat line: Yahoo has no real data
        return {}
    before = close[close.index < pd.Timestamp(year, 1, 1)]
    part = before.empty or (pd.Timestamp(year, 1, 1) - before.index[-1]).days > 15
    start_date, start = (inside.index[0], inside.iloc[0]) if part else (before.index[-1], before.iloc[-1])
    end_date, end = inside.index[-1], inside.iloc[-1]
    row = {"Start Date": start_date.date().isoformat(), "Start Price": round(float(start), 2),
           "End Date": end_date.date().isoformat(), "End Price": round(float(end), 2),
           "Gain %": round((end / start - 1) * 100, 2), "Part Year": "Yes" if part else "No",
           "Latest Date": close.index[-1].date().isoformat(), "Latest Price": round(float(close.iloc[-1]), 2),
           "Since Year End %": ""}
    if close.index[-1].year > year and today.year > year:
        row["Since Year End %"] = round((close.iloc[-1] / end - 1) * 100, 2)
    return row


def main():
    lists = pd.read_csv("past_winners.csv", dtype={"Symbol": str})
    lists["Symbol"] = lists["Symbol"].str.strip().str.upper()
    symbols = sorted(set(lists["Symbol"]))
    prices = download(symbols)
    print(f"Prices found for {len(prices)} of {len(symbols)} stocks")
    try:
        old = {(int(r["Year"]), r["Symbol"]): r for r in pd.read_csv(OUT, dtype=str).fillna("").to_dict("records")}
    except Exception:
        old = {}
    today = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30))).date()
    nse = listed_on_nse()
    rows = []
    for _, item in lists.drop_duplicates(["Year", "Symbol"]).iterrows():
        year, sym = int(item["Year"]), item["Symbol"]
        close = prices.get(sym)
        row = {"Year": year, "Symbol": sym}
        figures = yearly(close, year, today) if close is not None else None
        kept = old.get((year, sym))
        if figures:
            row.update(figures)
        elif figures is None and kept and kept.get("Gain %"):
            row.update({k: kept.get(k, "") for k in COLS[3:]})
        trading = close is not None and (today - close.index[-1].date()).days <= RECENT_DAYS
        if not trading and nse and sym not in nse:
            row["Status"] = "Delisted or renamed"
        elif row.get("Gain %", "") != "":
            row["Status"] = "OK"
        else:
            row["Status"] = "No price"
        rows.append(row)
    pd.DataFrame(rows, columns=COLS).to_csv(OUT, index=False)
    print(pd.DataFrame(rows, columns=COLS)["Status"].value_counts().to_string())
    if not prices:
        raise SystemExit("Yahoo returned no prices at all.")


if __name__ == "__main__":
    main()
