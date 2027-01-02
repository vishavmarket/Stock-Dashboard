import workdir  # noqa: F401  (must stay first: makes data/ the working folder)
import datetime
import os
import time
from datetime import timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf

# =====================================================================
# SETTINGS - change only the numbers in this block
# =====================================================================
MIN_PRICE = 10               # rupees: ignore stocks priced below this for rankings
MIN_AVG_VALUE_CR = 7         # rupees crore: minimum 20-day average daily value for rankings
VALUE_DAYS = 20              # trading days used for average traded value
RS_CUTOFF = 80               # top 20% = RS rating of 80 or above
NEAR_HIGH_PCT = 20           # "near 52-week high" = within 20% of it
NEAR_3M_HIGH_PCT = 20        # "near 3-month high" = within 20% of it
HIGH_3M_DAYS = 63            # trading days in the 3-month high window
MIN_BARS = 6                 # a stock needs this many trading days of prices to be listed at all (new IPOs join the groups from day 6)
MIN_GROUP_SIZE = 4           # sectors/industries with fewer eligible stocks are ignored
HISTORY_DAYS = 5             # trading days of RS and group history
MARKET_CLOSED_IST_HOUR = 17.5  # a price bar dated today is only trusted after 5:30 PM IST
FRESH_WAIT_MIN = 10          # minutes to wait between checks for the newest trading day
FRESH_WAIT_TRIES = 1         # waits before going on (the workflow retries several times a night)
NSE_FALLBACK = True          # if Yahoo is late, add the newest day from NSE's own daily file
NSE_FALLBACK_BELOW = 0.90    # ...used only when Yahoo has the newest day for fewer than this share
NSE_MAX_MOVE_PCT = 0.5       # ...and only for a stock whose NSE previous close matches Yahoo within this %
SCREEN_HISTORY_DAYS = 21     # trading days of screen and persistence history
WEEKS_HISTORY = 5            # weeks of group ranking history
SWING_NEAR_HIGH_PCT = 15     # swing: within this % of the 52-week high
SWING_RS3M_MIN = 80          # swing: RS 3M at or above this

# Stage 2 screen
S2_MIN_PRICE = 20            # rupees
S2_MIN_MCAP_CR = 200         # rupees crore
S2_NEAR_HIGH_PCT = 20        # within this % of the 52-week high
S2_MIN_52W_LOW_PCT = 30      # at least this % above the 52-week low
S2_MIN_RS1Y = 80             # RS 1Y must be above this
S2_MIN_VALUE_CR = 7          # rupees crore average daily value

# 20% in one month screen
M1_MIN_PRICE = 5             # rupees
M1_MIN_RETURN_PCT = 20       # 1 month return above this %
M1_MIN_VALUE_CR = 5          # rupees crore average daily value
M1_MIN_VOLUME_RATIO = 1.5    # 5-day average volume / 50-day average, at least this

# Display flags
EXTENDED_PCT = 25            # more than this % above the 50-day average = Extended
ACCUM_RATIO = 1.2            # up-volume / down-volume over 50 days at or above this
TIGHT_RATIO = 0.75           # ATR now below this share of ATR 3 months ago = Tightening
RESULTS_DAYS = 7             # results within this many days are flagged

# Market regime rules
REGIME_STRONG_ABOVE200 = 60
REGIME_STRONG_NEAR3M = 40
REGIME_STRONG_ADV = 1.2
REGIME_WEAK_ABOVE200 = 40
REGIME_WEAK_ADV = 0.9
REGIME_NARROW_ABOVE200 = 50
REGIME_NARROW_NEAR3M = 30

# Setup score weights (must add up to 1)
SCORE_RS = 0.50
SCORE_NEAR_HIGH = 0.20
SCORE_TREND = 0.15
SCORE_GROUP = 0.15

# Setup Score + Fin (a second score; the plain Setup Score above is not changed, so the scorecards stay comparable).
# = (1 - SCORE_FIN) x Setup Score + SCORE_FIN x Fin Score. Fin Score = weighted percentile rank (0-100, among eligible
# stocks with that figure) of the latest quarter's growth figures from financials.csv. Weights add up to 1.
SCORE_FIN = 0.30
FIN_PARTS = [("Profit YoY %", 0.40), ("Income YoY %", 0.30), ("EPS YoY %", 0.20), ("Profit QoQ %", 0.10)]
FIN_STALE_DAYS = 200      # results older than this count as missing (neutral 50 in the combined score)
FIN_TURNAROUND = 75.0     # profit YoY part for loss -> profit (growth cannot be worked out); loss cases get 0

# Narrow-range box (NR4 / NR7)
# Box = highest high and lowest low of the last N sessions (day 0 = the first of them).
# It is "narrow" if its width is at most ATR_MULT x the stock's normal daily range (ATR %,
# measured just before day 0) and at most MAX_PCT % of the price.
# A window containing a day with no range at all (high = low, i.e. price locked in a
# circuit or no trading) is never flagged.
NR_RULES = {4: {"atr_mult": 1.0, "max_pct": 8.0},
            7: {"atr_mult": 1.3, "max_pct": 10.0}}

# Scorecard
BEST_N = 20                  # picks recorded each night
PICK_DAYS = 21               # trading days each pick is judged over
BACKFILL_DAYS = 20           # past days replayed once, so results show sooner
# Scorecard 2: sector-leader narrow-range picks
SC2_MIN_STOCK_RS1Y = 80      # stock RS 1Y at or above this (top 20%)
SC2_MIN_INDUSTRY_RS1Y = 70   # industry RS 1Y at or above this
SC2_MIN_SECTOR_RS1Y = 50     # sector RS 1Y at or above this
SC2_NEAR_HIGH_PCT = 20       # within this % of the 52-week high
SC2_MAX_PICKS = 20           # at most this many picks a day

MARKET_INFO_LIMIT_SEC = 600      # share counts and market caps refreshed each night (stalest first)
RESULTS_LOOKUP_LIMIT_SEC = 420   # next-results dates refreshed each night (stalest first)
INFO_CACHE_FILE = "market_info_cache.csv"
CHUNK = 100                  # stocks per download batch
PICKS_FILE = "picks_log.csv"
BACKFILL_FILE = "backfill_done.csv"
PICK_COLS = ["Date", "Symbol", "Company Name", "Setup Score", "Price",
             "Return 21D %", "Benchmark 21D %", "Scorecard", "Source"]

WEIGHTS = {"3M": 0.40, "6M": 0.20, "9M": 0.20, "12M": 0.20}   # RS 1Y formula
PERIODS = {"1W": 5, "1M": 21, "3M": 63, "6M": 126, "9M": 189, "12M": 252}
GROUP_RETURNS = {"1D": 1, "1W": 5, "1M": 21, "3M": 63}
PERIOD_LABELS = list(PERIODS.keys())
META_COLS = ["S. No.", "Macro-Economic Sector", "Sector", "Industry",
             "Basic Industry", "Symbol", "Company Name"]
TODAY = pd.Timestamp(datetime.date.today())

BASE_STOCK_COLS = (META_COLS
                   + ["Data as of", "Price", "52W High", "% From 52W High",
                      "Avg Value (Cr, 20D)", "Passes Filters", "Within 20% of High"]
                   + [f"{p} %" for p in PERIOD_LABELS]
                   + [f"RS {p}" for p in PERIOD_LABELS]
                   + ["RS 1Y", "RS 1Y Rank", "Top 20% RS"])
TREND_COLS = ["50 DMA", "200 DMA", "Above 50 DMA", "Above 200 DMA", "50 Above 200",
              "200 DMA Rising", "52W Low", "% Above 52W Low", "Volume Ratio 5D/50D",
              "Swing Setup", "RS 3M Rank"]
SCREEN_TREND_COLS = ["150 DMA", "Market Cap (Cr)", "Stage 2 Screen", "20% Month Screen"]
EXTRA_COLS = ["1D %", "3M High", "% From 3M High", "Within 20% of 3M High"]
NEW_COLS = ["Setup Score", "% Above 50 DMA", "Extended", "Days Since 3M High",
            "New 52W High (5D)", "Days Top RS (21D)", "Days Stage 2 (21D)",
            "ATR % (14D)", "ATR % 3M Ago", "Tightening",
            "Up/Down Vol (50D)", "Accumulating",
            "Next Results", "Results Soon",
            "20 DMA", "% Above 20 DMA", "Above 20 DMA",
            "NR4", "NR7", "Inside Day"]
FIN_SCORE_COLS = ["Fin Score", "Setup Score + Fin"]      # new columns are only ever added at the end
STOCK_COLS = BASE_STOCK_COLS + TREND_COLS + SCREEN_TREND_COLS + EXTRA_COLS + NEW_COLS + FIN_SCORE_COLS

SCREEN_COLS = ["Symbol", "Company Name", "Sector", "Industry", "Price",
               "% From 52W High", "Within 20% of High", "RS 3M", "RS 1Y",
               "Above 50 DMA", "Above 200 DMA", "50 Above 200", "200 DMA Rising",
               "Volume Ratio 5D/50D", "Swing Setup", "1M %", "Avg Value (Cr, 20D)",
               "Market Cap (Cr)", "150 DMA", "Stage 2 Screen", "20% Month Screen"]

GROUP_MID = (["Stocks"]
             + [f"Median {p} %" for p in PERIOD_LABELS]
             + ["Median % From 52W High", "Within 20% of High (count)",
                "% Within 20% of High", "Within 20% of 3M High (count)",
                "% Within 20% of 3M High", "Top 20% RS (count)"]
             + [f"RS {p}" for p in PERIOD_LABELS]
             + ["RS 1Y", "Median Stock RS 3M", "Median Stock RS 1Y",
                "Top 20% Group", "Rank", "RS 3M Rank"])
SECTOR_COLS = ["Sector"] + GROUP_MID
INDUSTRY_COLS = ["Industry Key", "Sector", "Industry"] + GROUP_MID
BASIC_COLS = ["Basic Industry Key", "Sector", "Industry", "Basic Industry"] + GROUP_MID
BASIC_KEYS = ["Basic Industry Key", "Sector", "Industry", "Basic Industry"]

GROUP_PERF_COLS = (["Date", "Level", "Key", "Group", "Sector", "Industry", "Stocks"]
                   + [f"Median {p} %" for p in GROUP_RETURNS]
                   + ["% Above 20 DMA", "% Above 50 DMA",
                      "% Within 20% of High", "% Within 20% of 3M High"])


def positive_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if np.isfinite(number) and number > 0:
        return number
    return None


def next_results_date(code):
    try:
        cal = yf.Ticker(code).calendar
    except Exception:
        return None
    try:
        if isinstance(cal, dict):
            raw = cal.get("Earnings Date")
        elif cal is not None and hasattr(cal, "index") and "Earnings Date" in cal.index:
            raw = cal.loc["Earnings Date"]
        else:
            return None
        if raw is None:
            return None
        if isinstance(raw, (str, pd.Timestamp, datetime.date)):
            raw = [raw]
        dates = []
        for d in list(raw):
            ts = pd.to_datetime(d, errors="coerce")
            if pd.notna(ts):
                dates.append(pd.Timestamp(ts).normalize())
        future = [d for d in dates if d >= TODAY]
        return min(future) if future else None
    except Exception:
        return None


# ---------------------------------------------------------------------
# 1. Read the stock list
# ---------------------------------------------------------------------
meta = pd.read_csv("stocks.csv")
meta.columns = [c.strip() for c in meta.columns]
for col in META_COLS:
    meta[col] = meta[col].astype(str).str.strip()
meta["Symbol"] = meta["Symbol"].str.upper()
# rights entitlements (CAMLIN-RE1 ...) are not shares: never tracked
meta = meta[~(meta["Symbol"].str.contains(r"-RE\d*$", regex=True) | meta["Company Name"].str.upper().str.contains(r"[-\s]RE\d*$", regex=True))]
meta = meta.drop_duplicates(subset="Symbol").reset_index(drop=True)
meta["Yahoo Code"] = meta["Symbol"] + ".NS"
codes = meta["Yahoo Code"].tolist()


# ---------------------------------------------------------------------
# 2. Download two years of daily prices
# ---------------------------------------------------------------------
IST = timezone(timedelta(hours=5, minutes=30))


def ist_now():
    return datetime.datetime.now(IST)


def last_expected_trading_day():
    """Most recent weekday whose market close has passed (holidays are not known)."""
    now = ist_now()
    day = now.date()
    if now.hour + now.minute / 60 < MARKET_CLOSED_IST_HOUR:
        day -= timedelta(days=1)
    while day.weekday() >= 5:      # Saturday = 5, Sunday = 6
        day -= timedelta(days=1)
    return pd.Timestamp(day)


RUN_STARTED = ist_now()
EXPECTED_DAY = last_expected_trading_day()


def clean(df):
    df = df.copy()
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df.dropna(subset=["Close"])
    # A bar dated today, before the market has closed, is a half-finished day: drop it
    now = ist_now()
    if now.hour + now.minute / 60 < MARKET_CLOSED_IST_HOUR:
        df = df[df.index < pd.Timestamp(now.date())]
    return df


def wait_for_fresh_data():
    """Check a few big stocks. If Yahoo does not yet have the newest trading day, wait a bit."""
    probe = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"]
    expected = last_expected_trading_day()
    newest = None
    for attempt in range(FRESH_WAIT_TRIES + 1):
        try:
            raw = yf.download(probe, period="7d", interval="1d", auto_adjust=True,
                              group_by="ticker", threads=True, progress=False)
            dates = [clean(raw[c]).index.max() for c in probe]
            dates = [d for d in dates if pd.notna(d)]
            newest = max(dates) if dates else None
        except Exception as error:
            print("Freshness check failed:", error)
        if newest is not None and newest >= expected:
            print(f"Yahoo has {newest.date()} (expected {expected.date()}). Going on.")
            return
        shown = newest.date() if newest is not None else "nothing"
        print(f"Yahoo newest day is {shown}, expected {expected.date()}.")
        if attempt < FRESH_WAIT_TRIES:
            print(f"Waiting {FRESH_WAIT_MIN} minutes and checking again.")
            time.sleep(FRESH_WAIT_MIN * 60)
    print("Still not there (a market holiday or a Yahoo delay). Going on with the newest data.")


wait_for_fresh_data()


price_data = {}
for start in range(0, len(codes), CHUNK):
    batch = codes[start:start + CHUNK]
    print(f"Downloading stocks {start + 1} to {start + len(batch)} of {len(codes)}")
    try:
        raw = yf.download(batch, period="2y", interval="1d", auto_adjust=True,
                          group_by="ticker", threads=True, progress=False)
    except Exception as error:
        print("Batch failed:", error)
        continue
    for code in batch:
        try:
            df = clean(raw[code])
            if len(df) > 0:
                price_data[code] = df
        except Exception:
            pass
    time.sleep(2)

# Retry anything that was missing, one stock at a time
for code in codes:
    if code in price_data:
        continue
    time.sleep(1)
    try:
        df = clean(yf.Ticker(code).history(period="2y", auto_adjust=True))
        if len(df) > 0:
            price_data[code] = df
    except Exception:
        pass

print(f"Price data found for {len(price_data)} of {len(codes)} stocks")


def fetch_nse_daily_file(day):
    """NSE's own end-of-day file for one day (unofficial use of a public download; may fail)."""
    import io
    import requests
    url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{day:%d%m%Y}.csv"
    session = requests.Session()
    session.headers.update({
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
        "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/"})
    try:
        session.get("https://www.nseindia.com", timeout=20)
    except Exception:
        pass
    for attempt in range(3):
        try:
            reply = session.get(url, timeout=40)
            if reply.status_code == 404:
                print(f"NSE has not published the {day} file (holiday or not ready yet).")
                return None
            if reply.status_code == 200 and len(reply.content) > 10000:
                table = pd.read_csv(io.StringIO(reply.text), skipinitialspace=True, index_col=False)
                table.columns = [str(c).strip().upper() for c in table.columns]
                need = {"SYMBOL", "SERIES", "DATE1", "PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE",
                        "LOW_PRICE", "CLOSE_PRICE", "TTL_TRD_QNTY"}
                if not need.issubset(table.columns):
                    print("NSE file has unexpected columns:", list(table.columns)[:12])
                    return None
                return table
            print(f"NSE file request gave status {reply.status_code}")
        except Exception as error:
            print("NSE file request failed:", error)
        time.sleep(5)
    return None


def add_nse_final_bars(data, expected):
    """If Yahoo is late with the newest day, add it from NSE's own file. Never stops the run."""
    have = sum(1 for df in data.values() if df.index.max() >= expected)
    print(f"Yahoo has the {expected.date()} price for {have} of {len(data)} stocks")
    if not NSE_FALLBACK or have >= NSE_FALLBACK_BELOW * max(len(data), 1):
        return have, 0
    try:
        table = fetch_nse_daily_file(expected)
        if table is None:
            return have, 0
        for col in ["SYMBOL", "SERIES"]:
            table[col] = table[col].astype(str).str.strip().str.upper()
        table["DAY"] = pd.to_datetime(table["DATE1"].astype(str).str.strip(),
                                      format="%d-%b-%Y", errors="coerce")
        table = table[table["SERIES"].isin(["EQ", "BE", "BZ"]) & (table["DAY"] == expected)].copy()
        if table.empty:
            print("NSE file has no rows for the expected day; not used.")
            return have, 0
        for col in ["PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE", "TTL_TRD_QNTY"]:
            table[col] = pd.to_numeric(table[col], errors="coerce")
        table["PRI"] = table["SERIES"].map({"EQ": 0, "BE": 1, "BZ": 2})
        table = table.sort_values("PRI").drop_duplicates("SYMBOL").set_index("SYMBOL")
        added = skipped = 0
        for code in list(data.keys()):
            df = data[code]
            if df.index.max() >= expected:
                continue
            sym = code[:-3]
            if sym not in table.index:
                continue
            r = table.loc[sym]
            last_close = float(df["Close"].iloc[-1])
            vals = [r["OPEN_PRICE"], r["HIGH_PRICE"], r["LOW_PRICE"], r["CLOSE_PRICE"]]
            if (not np.isfinite(r["PREV_CLOSE"]) or r["PREV_CLOSE"] <= 0 or last_close <= 0
                    or abs(r["PREV_CLOSE"] / last_close - 1) * 100 > NSE_MAX_MOVE_PCT
                    or not all(np.isfinite(v) and v > 0 for v in vals)
                    or r["HIGH_PRICE"] < r["LOW_PRICE"]
                    or not np.isfinite(r["TTL_TRD_QNTY"])):
                skipped += 1
                continue
            row = {c: np.nan for c in df.columns}
            row.update({"Open": r["OPEN_PRICE"], "High": r["HIGH_PRICE"], "Low": r["LOW_PRICE"],
                        "Close": r["CLOSE_PRICE"], "Volume": r["TTL_TRD_QNTY"]})
            data[code] = pd.concat([df, pd.DataFrame(row, index=[expected])])
            added += 1
        print(f"Added the {expected.date()} price from NSE's file for {added} stocks "
              f"({skipped} left out because the previous close did not match Yahoo)")
        return have, added
    except Exception as error:
        print("NSE fallback failed (ignored):", error)
        return have, 0


YAHOO_HAD_LATEST, NSE_ADDED = add_nse_final_bars(price_data, EXPECTED_DAY)


# ---------------------------------------------------------------------
# 2a. New listings that Yahoo's data feed does not give: other Yahoo periods, then NSE's daily files
# ---------------------------------------------------------------------
NSE_BARS_FILE = "nse_new_listing_bars.csv"
NSE_BARS_COLS = ["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]
NSE_BARS_LIMIT_SEC = 600     # time allowed per night; the newest days are read first, the rest next night
NSE_BARS_MAX_DAYS = 260      # weekdays of history at most
NSE_SOURCED = set()          # symbols whose prices come from NSE's files


def listing_dates():
    try:
        t = pd.read_csv("ipo_tracking.csv", dtype=str).fillna("")
        out = {}
        for _, r in t.iterrows():
            d = pd.to_datetime(r["Listing Date"], format="%Y-%m-%d", errors="coerce")
            if pd.notna(d):
                out[str(r["Symbol"]).strip().upper()] = d
        return out
    except Exception as error:
        print("Could not read ipo_tracking.csv:", error)
        return {}


def fill_new_listings(data, listed, expected):
    short = {s: d for s, d in listed.items()
             if s + ".NS" in codes and len(data.get(s + ".NS", [])) < MIN_BARS}
    if not short:
        return
    # Yahoo refuses long periods for some very new symbols, so ask again in other ways
    for sym in short:
        code = sym + ".NS"
        for period in ["max", "1mo", "5d"]:
            try:
                df = clean(yf.Ticker(code).history(period=period, auto_adjust=True))
            except Exception:
                continue
            if len(df) > len(data.get(code, [])):
                data[code] = df
            if len(data.get(code, [])) >= MIN_BARS:
                break
        time.sleep(0.3)
    short = {s: d for s, d in short.items() if len(data.get(s + ".NS", [])) < max(MIN_BARS, 1)}
    try:
        cache = pd.read_csv(NSE_BARS_FILE, dtype={"Date": str, "Symbol": str})[NSE_BARS_COLS]
    except Exception:
        cache = pd.DataFrame(columns=NSE_BARS_COLS)
    # symbols already built from NSE files stay on NSE files, so their history does not disappear
    for sym in cache["Symbol"].unique():
        if sym in listed and sym + ".NS" in codes:
            yahoo = data.get(sym + ".NS", [])
            have = cache[(cache["Symbol"] == sym) & cache["Close"].notna()]
            if len(yahoo) < len(have) or sym in short:
                short[sym] = listed[sym]
    if not short:
        return
    done = set(zip(cache["Date"], cache["Symbol"]))
    oldest = (expected - pd.tseries.offsets.BDay(NSE_BARS_MAX_DAYS)).normalize()
    days = pd.bdate_range(max(min(short.values()), oldest), expected)
    started, failures, new_rows = time.time(), 0, []
    for day in reversed(days):
        key = day.date().isoformat()
        want = [s for s, d in short.items() if d <= day and (key, s) not in done]
        if not want:
            continue
        if time.time() - started > NSE_BARS_LIMIT_SEC or failures >= 10:
            print("Stopped reading NSE's daily files for new listings; the rest follow next night.")
            break
        table = fetch_nse_daily_file(day.date())
        if table is None:          # holiday, not published yet, or NSE refused
            failures += 1
            continue
        failures = 0
        table["SYMBOL"] = table["SYMBOL"].astype(str).str.strip().str.upper()
        table["SERIES"] = table["SERIES"].astype(str).str.strip().str.upper()
        table["DAY"] = pd.to_datetime(table["DATE1"].astype(str).str.strip(), format="%d-%b-%Y", errors="coerce")
        table = table[table["SERIES"].isin(["EQ", "BE", "BZ"]) & (table["DAY"] == day)]
        table = table.drop_duplicates("SYMBOL").set_index("SYMBOL")
        if table.empty:
            continue
        for sym in want:
            row = {"Date": key, "Symbol": sym}
            if sym in table.index:
                r = table.loc[sym]
                for name, col in [("Open", "OPEN_PRICE"), ("High", "HIGH_PRICE"), ("Low", "LOW_PRICE"),
                                  ("Close", "CLOSE_PRICE"), ("Volume", "TTL_TRD_QNTY")]:
                    row[name] = pd.to_numeric(r[col], errors="coerce")
            new_rows.append(row)
        time.sleep(0.5)
    if new_rows:
        added = pd.DataFrame(new_rows, columns=NSE_BARS_COLS)
        cache = added if cache.empty else pd.concat([cache, added], ignore_index=True)
    cache = cache[cache["Symbol"].isin(list(listed))].drop_duplicates(["Date", "Symbol"], keep="last")
    cache.sort_values(["Symbol", "Date"]).to_csv(NSE_BARS_FILE, index=False)
    for sym in short:
        t = cache[cache["Symbol"] == sym].copy()
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            t[col] = pd.to_numeric(t[col], errors="coerce")
        t = t.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
        if len(t) == 0 or len(t) < len(data.get(sym + ".NS", [])):
            continue
        t.index = pd.to_datetime(t["Date"], format="%Y-%m-%d")
        data[sym + ".NS"] = t.sort_index()[["Open", "High", "Low", "Close", "Volume"]]
        NSE_SOURCED.add(sym)
    print(f"NSE daily files gave prices for {len(NSE_SOURCED)} new listings")


try:
    LISTED = listing_dates()
    fill_new_listings(price_data, LISTED, EXPECTED_DAY)
except Exception as error:      # never stops the price update
    LISTED = {}
    print("New-listing price fill failed (ignored):", error)


# ---------------------------------------------------------------------
# 2b. Share counts and market caps
# ---------------------------------------------------------------------
def fetch_market_info(code):
    try:
        info = yf.Ticker(code).fast_info
    except Exception:
        return None, None
    shares, mcap = None, None
    try:
        shares = positive_number(info["shares"])
    except Exception:
        pass
    try:
        mcap = positive_number(info["market_cap"])
    except Exception:
        pass
    if not shares and not mcap:          # some new or thinly traded listings only have it in Yahoo's fuller profile
        try:
            full = yf.Ticker(code).info
            shares = positive_number(full.get("sharesOutstanding"))
            mcap = positive_number(full.get("marketCap"))
        except Exception:
            pass
    return shares, mcap


SHARES, MCAP_NOW = {}, {}
RESULTS = {}
CACHE_COLS = ["Yahoo Code", "Shares", "Market Cap", "Info Fetched", "Next Results", "Results Fetched"]
OLD = "2000-01-01"
today_text = ist_now().date().isoformat()


def load_info_cache():
    """Share counts and results dates change slowly, so they are kept between runs."""
    try:
        cache = pd.read_csv(INFO_CACHE_FILE, dtype=str).fillna("")
        for col in CACHE_COLS:
            if col not in cache.columns:
                cache[col] = ""
        return cache[CACHE_COLS].set_index("Yahoo Code").to_dict("index")
    except Exception:
        pass
    seeded = {}
    try:   # first time only: start from the last saved stock table
        old = pd.read_csv("stocks_rs.csv")
        for _, r in old.iterrows():
            code = str(r["Symbol"]).upper() + ".NS"
            mcap = positive_number(r.get("Market Cap (Cr)"))
            price = positive_number(r.get("Price"))
            shares = mcap * 1e7 / price if mcap and price else None
            nxt = str(r.get("Next Results", "") or "")
            seeded[code] = {"Shares": f"{shares:.0f}" if shares else "",
                            "Market Cap": f"{mcap * 1e7:.0f}" if mcap else "",
                            "Info Fetched": OLD, "Next Results": nxt if nxt != "nan" else "",
                            "Results Fetched": OLD}
    except Exception:
        pass
    return seeded


info_cache = load_info_cache()
for code in price_data:
    info_cache.setdefault(code, {"Shares": "", "Market Cap": "", "Info Fetched": "",
                                 "Next Results": "", "Results Fetched": ""})

started = time.time()
print("Fetching share counts and market caps (stalest first)")
order = sorted(price_data.keys(), key=lambda c: info_cache[c].get("Info Fetched", "") or "")
done = 0
for code in order:
    if time.time() - started > MARKET_INFO_LIMIT_SEC:
        print("Time limit reached for market data; the rest keep their saved values.")
        break
    shares, mcap = fetch_market_info(code)
    if shares or mcap:
        info_cache[code]["Shares"] = f"{shares:.0f}" if shares else info_cache[code].get("Shares", "")
        info_cache[code]["Market Cap"] = f"{mcap:.0f}" if mcap else info_cache[code].get("Market Cap", "")
        info_cache[code]["Info Fetched"] = today_text
        done += 1
    time.sleep(0.2)
print(f"Refreshed share counts for {done} stocks")

# ---------------------------------------------------------------------
# 2c. Next results dates (unofficial free source, may be missing)
# ---------------------------------------------------------------------
def results_priority(code):
    c = info_cache[code]
    nxt = c.get("Next Results", "")
    out_of_date = (not nxt) or nxt < today_text
    return (0 if out_of_date else 1, c.get("Results Fetched", "") or "")


started = time.time()
print("Looking up next results dates (stalest first)")
done = 0
for code in sorted(price_data.keys(), key=results_priority):
    if time.time() - started > RESULTS_LOOKUP_LIMIT_SEC:
        print("Time limit reached for results dates; the rest keep their saved values.")
        break
    found = next_results_date(code)
    info_cache[code]["Results Fetched"] = today_text
    if found is not None:
        info_cache[code]["Next Results"] = found.date().isoformat()
        done += 1
    time.sleep(0.2)
print(f"Refreshed results dates for {done} stocks")

for code in price_data:
    c = info_cache[code]
    shares = positive_number(c.get("Shares"))
    mcap = positive_number(c.get("Market Cap"))
    if shares:
        SHARES[code] = shares
    if mcap:
        MCAP_NOW[code] = mcap
    nxt = pd.to_datetime(c.get("Next Results") or None, errors="coerce")
    if pd.notna(nxt) and nxt >= TODAY:
        RESULTS[code] = pd.Timestamp(nxt).normalize()
try:
    cache_out = pd.DataFrame([{"Yahoo Code": k, **v} for k, v in info_cache.items()])
    cache_out[CACHE_COLS].sort_values("Yahoo Code").to_csv(INFO_CACHE_FILE, index=False)
except Exception as error:
    print("Could not save", INFO_CACHE_FILE, ":", error)
print(f"Share counts for {len(SHARES)} stocks; market caps for {len(MCAP_NOW)} stocks; "
      f"results dates for {len(RESULTS)} stocks")

# Find the last trading days (days where at least half the stocks traded)
date_counts = {}
for df in price_data.values():
    for ts in df.index:
        date_counts[ts] = date_counts.get(ts, 0) + 1
enough = 0.5 * len(price_data)
good_dates = sorted(ts for ts, n in date_counts.items() if n >= enough)
if not good_dates:
    raise SystemExit("No price data was downloaded. Check the Actions log.")
as_of_dates = good_dates[-SCREEN_HISTORY_DAYS:]
rs_dates = as_of_dates[-HISTORY_DAYS:]

# Last trading day of each of the last few calendar weeks
week_last = {}
for ts in good_dates:
    iso = ts.isocalendar()
    week_last[(iso[0], iso[1])] = ts
weekly_dates = sorted(week_last.values())[-WEEKS_HISTORY:]


# ---------------------------------------------------------------------
# 3. Calculate each stock as on a given date
# ---------------------------------------------------------------------
def narrow_range_flag(high, low, atr_pct, price, n):
    """Yes if the last n sessions stayed inside a narrow box (see NR_RULES)."""
    if len(high) < n + 15:
        return "No"
    h = high.tail(n)
    l = low.tail(n)
    if ((h - l) <= 0).any():          # a locked / no-range day: not a real consolidation
        return "No"
    box_pct = (float(h.max()) - float(l.min())) / price * 100
    before = atr_pct.iloc[-(n + 1)]   # normal daily range just before day 0
    if pd.isna(before) or before <= 0:
        return "No"
    rule = NR_RULES[n]
    limit = min(rule["atr_mult"] * float(before), rule["max_pct"])
    return "Yes" if box_pct <= limit else "No"


def stock_row(code, df, as_of):
    d = df[df.index <= as_of]
    if len(d) < MIN_BARS:
        return None
    last_date = d.index[-1]
    close = d["Close"].astype(float)
    high = d["High"].astype(float)
    low = d["Low"].astype(float)
    volume = d["Volume"].astype(float)
    price = float(close.iloc[-1])
    high_52 = float(high.tail(252).max())
    high_3m = float(high.tail(HIGH_3M_DAYS).max())
    low_52 = float(low.tail(252).min())
    value = float((close * volume).tail(VALUE_DAYS).mean())

    sma20 = float(close.tail(20).mean()) if len(close) >= 20 else np.nan
    sma50 = float(close.tail(50).mean()) if len(close) >= 50 else np.nan
    sma150 = float(close.tail(150).mean()) if len(close) >= 150 else np.nan
    sma200 = float(close.tail(200).mean()) if len(close) >= 200 else np.nan
    sma200_past = float(close.iloc[-220:-20].mean()) if len(close) >= 220 else np.nan
    vol50 = float(volume.tail(50).mean()) if len(volume) >= 50 else np.nan
    vol5 = float(volume.tail(5).mean()) if len(volume) >= 5 else np.nan
    vol_ratio = vol5 / vol50 if (vol50 and vol50 > 0) else np.nan

    # Days since the 3-month high (0 = the high was made on the latest day)
    h63 = high.tail(HIGH_3M_DAYS).values
    days_since_3m = int(len(h63) - 1 - np.argmax(h63))

    # New 52-week high made in the last 5 trading days
    if len(high) >= 257:
        prior_52 = float(high.iloc[-257:-5].max())
        new_high_5d = "Yes" if float(high.tail(5).max()) >= prior_52 else "No"
    else:
        new_high_5d = "No"

    # ATR (14-day) as % of price, now and 3 months ago
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()],
                   axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_pct_series = atr / close * 100
    atr_now = float(atr.iloc[-1]) / price * 100 if pd.notna(atr.iloc[-1]) else np.nan
    if len(atr) >= 64 and pd.notna(atr.iloc[-64]):
        atr_past = float(atr.iloc[-64]) / float(close.iloc[-64]) * 100
    else:
        atr_past = np.nan

    # Narrow-range box (NR4 / NR7) and inside day
    nr4 = narrow_range_flag(high, low, atr_pct_series, price, 4)
    nr7 = narrow_range_flag(high, low, atr_pct_series, price, 7)
    inside = "No"
    if len(high) >= 2 and float(high.iloc[-1]) > float(low.iloc[-1]):
        if float(high.iloc[-1]) <= float(high.iloc[-2]) and float(low.iloc[-1]) >= float(low.iloc[-2]):
            inside = "Yes"

    # Up-volume vs down-volume over the last 50 days
    chg = close.diff().tail(50)
    vol_tail = volume.tail(50)
    up_vol = float(vol_tail[chg > 0].sum())
    down_vol = float(vol_tail[chg < 0].sum())
    updown = up_vol / down_vol if down_vol > 0 else np.nan

    shares = SHARES.get(code)
    if shares:
        mcap_cr = shares * price / 1e7
    elif code in MCAP_NOW:
        mcap_cr = MCAP_NOW[code] / 1e7
    else:
        mcap_cr = np.nan

    row = {
        "Yahoo Code": code,
        "Data as of": last_date.date().isoformat(),
        "Price": round(price, 2),
        "52W High": round(high_52, 2),
        "% From 52W High": round((price / high_52 - 1) * 100, 2),
        "3M High": round(high_3m, 2),
        "% From 3M High": round((price / high_3m - 1) * 100, 2),
        "Avg Value (Cr, 20D)": round(value / 1e7, 2),
        "Fresh": (as_of - last_date).days <= 5,
        "52W Low": round(low_52, 2),
        "% Above 52W Low": round((price / low_52 - 1) * 100, 2),
        "20 DMA": round(sma20, 2),
        "50 DMA": round(sma50, 2),
        "150 DMA": round(sma150, 2),
        "200 DMA": round(sma200, 2),
        "% Above 20 DMA": round((price / sma20 - 1) * 100, 2) if pd.notna(sma20) else np.nan,
        "Above 20 DMA": "Yes" if price > sma20 else "No",
        "% Above 50 DMA": round((price / sma50 - 1) * 100, 2) if pd.notna(sma50) else np.nan,
        "Above 50 DMA": "Yes" if price > sma50 else "No",
        "Above 200 DMA": "Yes" if price > sma200 else "No",
        "50 Above 200": "Yes" if sma50 > sma200 else "No",
        "200 DMA Rising": "Yes" if sma200 > sma200_past else "No",
        "Volume Ratio 5D/50D": round(vol_ratio, 2),
        "Market Cap (Cr)": round(mcap_cr, 0),
        "Days Since 3M High": days_since_3m,
        "New 52W High (5D)": new_high_5d,
        "NR4": nr4,
        "NR7": nr7,
        "Inside Day": inside,
        "ATR % (14D)": round(atr_now, 2),
        "ATR % 3M Ago": round(atr_past, 2),
        "Up/Down Vol (50D)": round(updown, 2),
    }
    for label, days in {**GROUP_RETURNS, **PERIODS}.items():
        if len(close) > days:
            past = float(close.iloc[-1 - days])
            row[f"{label} %"] = round((price / past - 1) * 100, 2)
        else:
            row[f"{label} %"] = np.nan
    return row


def percentile(values, mask):
    result = pd.Series(np.nan, index=values.index, dtype=float)
    result[mask] = values[mask].rank(pct=True) * 100
    return result


def results_soon(code, as_of):
    d = RESULTS.get(code)
    if d is None:
        return False
    days = (d - pd.Timestamp(as_of).normalize()).days
    return 0 <= days <= RESULTS_DAYS


def build_stocks(as_of):
    rows = []
    for code, df in price_data.items():
        row = stock_row(code, df, as_of)
        if row:
            rows.append(row)
    t = meta.merge(pd.DataFrame(rows), on="Yahoo Code", how="left")

    numeric = (["Price", "52W High", "% From 52W High", "3M High", "% From 3M High",
                "Avg Value (Cr, 20D)", "52W Low", "% Above 52W Low", "20 DMA", "50 DMA",
                "150 DMA", "200 DMA", "% Above 20 DMA", "% Above 50 DMA",
                "Volume Ratio 5D/50D", "Market Cap (Cr)", "Days Since 3M High",
                "ATR % (14D)", "ATR % 3M Ago", "Up/Down Vol (50D)"]
               + [f"{p} %" for p in GROUP_RETURNS]
               + [f"{p} %" for p in PERIOD_LABELS])
    for col in numeric:
        t[col] = pd.to_numeric(t[col], errors="coerce")

    fresh = t["Fresh"].fillna(False).astype(bool)
    base = fresh & t["Price"].notna()
    ok = (t["Price"] >= MIN_PRICE) & (t["Avg Value (Cr, 20D)"] >= MIN_AVG_VALUE_CR) & fresh

    t["Passes Filters"] = np.where(ok, "Yes", "No")
    t["Within 20% of High"] = np.where(ok & (t["% From 52W High"] >= -NEAR_HIGH_PCT), "Yes", "No")
    t["Within 20% of 3M High"] = np.where(ok & (t["% From 3M High"] >= -NEAR_3M_HIGH_PCT), "Yes", "No")
    for p in PERIOD_LABELS:
        t[f"RS {p}"] = percentile(t[f"{p} %"], ok).round(1)
    t["RS 1Y"] = sum(w * t[f"RS {p}"] for p, w in WEIGHTS.items()).round(1)
    t["RS 1Y Rank"] = t["RS 1Y"].where(ok).rank(ascending=False, method="min").astype("Int64")
    t["RS 3M Rank"] = t["RS 3M"].where(ok).rank(ascending=False, method="min").astype("Int64")
    t["Top 20% RS"] = np.where(ok & (t["RS 1Y"] >= RS_CUTOFF), "Yes", "No")
    t["Swing Setup"] = np.where(
        ok
        & (t["Above 50 DMA"] == "Yes")
        & (t["Above 200 DMA"] == "Yes")
        & (t["50 Above 200"] == "Yes")
        & (t["200 DMA Rising"] == "Yes")
        & (t["% From 52W High"] >= -SWING_NEAR_HIGH_PCT)
        & (t["RS 3M"] >= SWING_RS3M_MIN),
        "Yes", "No")

    # Stage 2 screen
    t["Stage 2 Screen"] = np.where(
        base
        & (t["Price"] > S2_MIN_PRICE)
        & (t["Market Cap (Cr)"] > S2_MIN_MCAP_CR)
        & (t["Price"] > t["50 DMA"])
        & (t["50 DMA"] > t["150 DMA"])
        & (t["150 DMA"] > t["200 DMA"])
        & (t["200 DMA Rising"] == "Yes")
        & (t["% From 52W High"] >= -S2_NEAR_HIGH_PCT)
        & (t["% Above 52W Low"] >= S2_MIN_52W_LOW_PCT)
        & (t["RS 1Y"] > S2_MIN_RS1Y)
        & (t["Avg Value (Cr, 20D)"] >= S2_MIN_VALUE_CR),
        "Yes", "No")

    # 20% in one month screen
    t["20% Month Screen"] = np.where(
        base
        & (t["Price"] > M1_MIN_PRICE)
        & (t["1M %"] > M1_MIN_RETURN_PCT)
        & (t["Price"] > t["200 DMA"])
        & (t["Avg Value (Cr, 20D)"] >= M1_MIN_VALUE_CR)
        & (t["Volume Ratio 5D/50D"] >= M1_MIN_VOLUME_RATIO),
        "Yes", "No")

    # Display flags
    t["Extended"] = np.where(t["% Above 50 DMA"] > EXTENDED_PCT, "Yes", "No")
    t["Tightening"] = np.where(t["ATR % (14D)"] < TIGHT_RATIO * t["ATR % 3M Ago"], "Yes", "No")
    t["Accumulating"] = np.where(t["Up/Down Vol (50D)"] >= ACCUM_RATIO, "Yes", "No")
    t["Next Results"] = t["Yahoo Code"].map(
        lambda c: RESULTS[c].date().isoformat() if c in RESULTS else "")
    t["Results Soon"] = np.where([results_soon(c, as_of) for c in t["Yahoo Code"]], "Yes", "No")

    t["Industry Key"] = t["Sector"] + " | " + t["Industry"]
    t["Basic Industry Key"] = t["Industry Key"] + " | " + t["Basic Industry"].fillna("").astype(str)
    return t, ok


stock_cache = {}


def get_stocks(as_of):
    if as_of not in stock_cache:
        stock_cache[as_of] = build_stocks(as_of)
    return stock_cache[as_of]


# ---------------------------------------------------------------------
# 4. Group sectors and industries (RS ranking)
# ---------------------------------------------------------------------
def build_groups(t, ok, keys):
    src = t[ok].copy()
    src["Within"] = (src["Within 20% of High"] == "Yes").astype(int)
    src["Within3"] = (src["Within 20% of 3M High"] == "Yes").astype(int)
    src["Top"] = (src["Top 20% RS"] == "Yes").astype(int)

    agg = {"Stocks": ("Symbol", "count")}
    for p in PERIOD_LABELS:
        agg[f"Median {p} %"] = (f"{p} %", "median")
    agg["Median % From 52W High"] = ("% From 52W High", "median")
    agg["Within 20% of High (count)"] = ("Within", "sum")
    agg["Within 20% of 3M High (count)"] = ("Within3", "sum")
    agg["Top 20% RS (count)"] = ("Top", "sum")
    agg["Median Stock RS 3M"] = ("RS 3M", "median")
    agg["Median Stock RS 1Y"] = ("RS 1Y", "median")

    g = src.groupby(keys).agg(**agg).reset_index()
    g = g[g["Stocks"] >= MIN_GROUP_SIZE].copy()
    g["% Within 20% of High"] = (g["Within 20% of High (count)"] / g["Stocks"] * 100).round(1)
    g["% Within 20% of 3M High"] = (g["Within 20% of 3M High (count)"] / g["Stocks"] * 100).round(1)
    for p in PERIOD_LABELS:
        g[f"RS {p}"] = (g[f"Median {p} %"].rank(pct=True) * 100).round(1)
    g["RS 1Y"] = sum(w * g[f"RS {p}"] for p, w in WEIGHTS.items()).round(1)
    g["Top 20% Group"] = np.where(g["RS 1Y"] >= RS_CUTOFF, "Yes", "No")
    g["Rank"] = g["RS 1Y"].rank(ascending=False, method="min").astype("Int64")
    g["RS 3M Rank"] = g["RS 3M"].rank(ascending=False, method="min").astype("Int64")
    return g.sort_values("RS 1Y", ascending=False).round(2)


def build_group_performance(t, ok, day):
    src = t[ok].copy()
    src["Near"] = (src["Within 20% of High"] == "Yes").astype(int)
    src["Near3"] = (src["Within 20% of 3M High"] == "Yes").astype(int)
    # a stock too new to have the 20 or 50-day average is left out of that share (it used to count as "not above")
    src["A20"] = np.where(src["% Above 20 DMA"].isna(), np.nan, (src["Above 20 DMA"] == "Yes").astype(float))
    src["A50"] = np.where(src["% Above 50 DMA"].isna(), np.nan, (src["Above 50 DMA"] == "Yes").astype(float))
    frames = []
    for level in ["Sector", "Industry"]:
        keys = ["Sector"] if level == "Sector" else ["Sector", "Industry"]
        agg = {"Stocks": ("Symbol", "count"), "Near": ("Near", "sum"),
               "Near3": ("Near3", "sum"), "A20": ("A20", "sum"), "A50": ("A50", "sum"),
               "A20n": ("A20", "count"), "A50n": ("A50", "count")}
        for p in GROUP_RETURNS:
            agg[f"Median {p} %"] = (f"{p} %", "median")
        g = src.groupby(keys).agg(**agg).reset_index()
        g = g[g["Stocks"] >= MIN_GROUP_SIZE].copy()
        if level == "Sector":
            g["Industry"] = ""
            g["Key"] = g["Sector"]
            g["Group"] = g["Sector"]
        else:
            g["Key"] = g["Sector"] + " | " + g["Industry"]
            g["Group"] = g["Industry"]
        g["Level"] = level
        g["Date"] = day
        g["% Within 20% of High"] = g["Near"] / g["Stocks"] * 100
        g["% Within 20% of 3M High"] = g["Near3"] / g["Stocks"] * 100
        g["% Above 20 DMA"] = g["A20"] / g["A20n"].replace(0, np.nan) * 100
        g["% Above 50 DMA"] = g["A50"] / g["A50n"].replace(0, np.nan) * 100
        frames.append(g)
    out = pd.concat(frames, ignore_index=True)
    return out[GROUP_PERF_COLS]


def market_regime(t, ok, day):
    el = t[ok]
    if el.empty:
        return None
    above50 = (el["Above 50 DMA"] == "Yes").mean() * 100
    above200 = (el["Above 200 DMA"] == "Yes").mean() * 100
    near52 = (el["Within 20% of High"] == "Yes").mean() * 100
    near3 = (el["Within 20% of 3M High"] == "Yes").mean() * 100
    up = int((el["1W %"] > 0).sum())
    down = int((el["1W %"] < 0).sum())
    adv = up / down if down else np.nan

    if above200 >= REGIME_STRONG_ABOVE200 and near3 >= REGIME_STRONG_NEAR3M and adv >= REGIME_STRONG_ADV:
        label = "Broad uptrend"
    elif above200 < REGIME_WEAK_ABOVE200 and adv < REGIME_WEAK_ADV:
        label = "Weak"
    elif above200 >= REGIME_NARROW_ABOVE200 and near3 < REGIME_NARROW_NEAR3M:
        label = "Narrowing"
    else:
        label = "Mixed"

    return {
        "Date": day,
        "Regime": label,
        "Eligible stocks": len(el),
        "% Above 50-day": round(above50, 1),
        "% Above 200-day": round(above200, 1),
        "% Within 20% of 52W high": round(near52, 1),
        "% Within 20% of 3M high": round(near3, 1),
        "Advance/decline (1W)": round(adv, 2) if pd.notna(adv) else np.nan,
    }


def add_setup_score(t, ok, ind, sec):
    # Group part = half sector RS 1Y + half industry RS 1Y.
    # Either one is taken as a neutral 50 if that group is not ranked.
    ind_rs = ind.set_index("Industry Key")["RS 1Y"]
    sec_rs = sec.set_index("Sector")["RS 1Y"]
    group_part = (0.5 * t["Sector"].map(sec_rs).fillna(50)
                  + 0.5 * t["Industry Key"].map(ind_rs).fillna(50))
    rs_part = 0.5 * t["RS 1Y"] + 0.5 * t["RS 3M"]
    near_part = (0.5 * (100 + t["% From 52W High"] * 5).clip(0, 100)
                 + 0.5 * (100 + t["% From 3M High"] * 5).clip(0, 100))
    trend_count = sum((t[c] == "Yes").astype(float)
                      for c in ["Above 50 DMA", "Above 200 DMA", "50 Above 200", "200 DMA Rising"])
    trend_part = trend_count / 4 * 100
    score = (SCORE_RS * rs_part + SCORE_NEAR_HIGH * near_part
             + SCORE_TREND * trend_part + SCORE_GROUP * group_part)
    t["Setup Score"] = np.where(ok, score.round(1), np.nan)


def add_fin_score(t, ok):
    """Adds 'Fin Score' and 'Setup Score + Fin' (latest day only). Never raises: on any problem both stay blank."""
    t["Fin Score"] = np.nan
    t["Setup Score + Fin"] = np.nan
    try:
        f = pd.read_csv("financials.csv")
        f = f[f["Status"] == "OK"].copy()
        if f.empty:
            return
        f["Symbol"] = f["Symbol"].astype(str).str.upper()
        fin = f.drop_duplicates("Symbol").set_index("Symbol").reindex(t["Symbol"].astype(str).str.upper())
        fin.index = t.index
        eligible = pd.Series(np.asarray(ok), index=t.index).astype(bool)
        quarter_end = pd.to_datetime(fin["Quarter End"], errors="coerce")
        usable = eligible & ((TODAY - quarter_end).dt.days <= FIN_STALE_DAYS)     # no result or too old -> False
        parts = []
        for col, weight in FIN_PARTS:
            value = pd.to_numeric(fin[col], errors="coerce").where(usable)
            pct = pd.Series(np.nan, index=t.index)
            has = value.notna()
            pct[has] = value[has].rank(pct=True) * 100
            if col == "Profit YoY %":
                note = fin["Profit Note"].fillna("").astype(str)
                pct = pct.where(~(usable & ~has & (note == "Turnaround")), FIN_TURNAROUND)
                pct = pct.where(~(usable & ~has & note.isin(["Fell to loss", "Loss"])), 0.0)
            parts.append((pct, weight))
        top = sum(p.fillna(0) * w for p, w in parts)
        bottom = sum(p.notna().astype(float) * w for p, w in parts)
        fin_part = (top / bottom).where(bottom > 0)          # missing figures are left out and the rest re-weighted
        t["Fin Score"] = np.where(usable, fin_part.round(1), np.nan)
        neutral = fin_part.where(usable).fillna(50.0)         # eligible but no usable results: neutral 50
        combined = (1 - SCORE_FIN) * t["Setup Score"] + SCORE_FIN * neutral
        t["Setup Score + Fin"] = np.where(eligible & t["Setup Score"].notna(), combined.round(1), np.nan)
    except Exception as error:
        print("Fin score skipped:", error)
        t["Fin Score"] = np.nan
        t["Setup Score + Fin"] = np.nan


def forward_return(code, day):
    df = price_data.get(code)
    if df is None:
        return None
    pos = int(df.index.get_indexer([pd.Timestamp(day)])[0])
    if pos < 0 or pos + PICK_DAYS >= len(df):
        return None
    start = float(df["Close"].iloc[pos])
    end = float(df["Close"].iloc[pos + PICK_DAYS])
    return (end / start - 1) * 100


def make_picks(t, ok, ind, sec, kind):
    """Picks for one day. kind = 'Setup' (best setup scores) or 'Sector NR'."""
    cand = t.loc[t["Setup Score"].notna()].copy()
    if kind == "Sector NR":
        ind_rs = ind.set_index("Industry Key")["RS 1Y"]
        sec_rs = sec.set_index("Sector")["RS 1Y"]
        cand["Ind RS"] = cand["Industry Key"].map(ind_rs)
        cand["Sec RS"] = cand["Sector"].map(sec_rs)
        cand = cand[((cand["NR4"] == "Yes") | (cand["NR7"] == "Yes"))
                    & (cand["RS 1Y"] >= SC2_MIN_STOCK_RS1Y)
                    & (cand["% From 52W High"] >= -SC2_NEAR_HIGH_PCT)
                    & (cand["Ind RS"] >= SC2_MIN_INDUSTRY_RS1Y)
                    & (cand["Sec RS"] >= SC2_MIN_SECTOR_RS1Y)]
        n = SC2_MAX_PICKS
    else:
        n = BEST_N
    return cand.nlargest(n, "Setup Score")


def pick_frame(picks, day, kind, source):
    return pd.DataFrame({
        "Date": day,
        "Symbol": picks["Symbol"].values,
        "Company Name": picks["Company Name"].values,
        "Setup Score": picks["Setup Score"].values,
        "Price": picks["Price"].values,
        "Return 21D %": np.nan,
        "Benchmark 21D %": np.nan,
        "Scorecard": kind,
        "Source": source,
    })


def load_picks_log():
    if not os.path.exists(PICKS_FILE):
        return pd.DataFrame(columns=PICK_COLS)
    log = pd.read_csv(PICKS_FILE, dtype={"Date": str, "Symbol": str})
    if "Scorecard" not in log.columns:
        log["Scorecard"] = "Setup"
    if "Source" not in log.columns:
        log["Source"] = "live"
    log["Scorecard"] = log["Scorecard"].fillna("Setup")
    log["Source"] = log["Source"].fillna("live")
    return log


def put_picks(log, new, day, kind):
    """Replace that day's rows of one scorecard with the new rows."""
    keep = log[~((log["Date"] == day) & (log["Scorecard"] == kind))]
    return pd.concat([keep, new], ignore_index=True) if len(new) else keep


def update_picks_log(latest, day, ind, sec):
    log = load_picks_log()
    for kind in ["Setup", "Sector NR"]:
        picks = make_picks(latest, latest_ok, ind, sec, kind)
        log = put_picks(log, pick_frame(picks, day, kind, "live"), day, kind)
        print(f"Scorecard '{kind}': {len(picks)} picks today")

    # Replay past days once, so the scorecard has results before a month has passed.
    # Uses today's stock list and today's price history (see the How it works tab).
    done = set()
    if os.path.exists(BACKFILL_FILE):
        done = set(pd.read_csv(BACKFILL_FILE, dtype=str)["Date"])
    start = len(good_dates) - 1 - PICK_DAYS
    added = 0
    for k in range(BACKFILL_DAYS):
        if start - k < 260:
            break
        past = good_dates[start - k]
        pday = pd.Timestamp(past).date().isoformat()
        if pday in done:
            continue
        t_p, ok_p = build_stocks(past)
        sec_p = build_groups(t_p, ok_p, ["Sector"])
        ind_p = build_groups(t_p, ok_p, ["Industry Key", "Sector", "Industry"])
        add_setup_score(t_p, ok_p, ind_p, sec_p)
        for kind in ["Setup", "Sector NR"]:
            have = log[(log["Date"] == pday) & (log["Scorecard"] == kind)]
            if len(have):
                continue
            picks = make_picks(t_p, ok_p, ind_p, sec_p, kind)
            log = put_picks(log, pick_frame(picks, pday, kind, "backfill"), pday, kind)
            added += len(picks)
        done.add(pday)
        del t_p, ok_p
    pd.DataFrame({"Date": sorted(done)}).to_csv(BACKFILL_FILE, index=False)

    bench_cache = {}

    def benchmark(d):
        if d not in bench_cache:
            vals = [forward_return(c, d) for c in price_data]
            vals = [v for v in vals if v is not None]
            bench_cache[d] = round(float(np.median(vals)), 2) if vals else np.nan
        return bench_cache[d]

    filled = 0
    for idx in log.index[log["Return 21D %"].isna()]:
        r = forward_return(f"{log.at[idx, 'Symbol']}.NS", log.at[idx, "Date"])
        if r is not None:
            log.at[idx, "Return 21D %"] = round(r, 2)
            log.at[idx, "Benchmark 21D %"] = benchmark(log.at[idx, "Date"])
            filled += 1
    log = log.sort_values(["Scorecard", "Date", "Setup Score"], ascending=[True, True, False])
    log[PICK_COLS].to_csv(PICKS_FILE, index=False)
    print(f"Scorecard: {added} backfill picks added; {filled} picks judged")


# ---------------------------------------------------------------------
# 5. Daily history, regime and persistence (last 21 trading days)
# ---------------------------------------------------------------------
stock_hist, sector_hist, industry_hist, screen_hist, group_hist = [], [], [], [], []
regime_hist = []
persist_top, persist_s2 = {}, {}
for as_of in as_of_dates:
    t, ok = get_stocks(as_of)
    day = pd.Timestamp(as_of).date().isoformat()

    reg = market_regime(t, ok, day)
    if reg:
        regime_hist.append(reg)

    for sym in t.loc[t["Top 20% RS"] == "Yes", "Symbol"]:
        persist_top[sym] = persist_top.get(sym, 0) + 1
    for sym in t.loc[t["Stage 2 Screen"] == "Yes", "Symbol"]:
        persist_s2[sym] = persist_s2.get(sym, 0) + 1

    any_screen = ((t["Swing Setup"] == "Yes")
                  | (t["Stage 2 Screen"] == "Yes")
                  | (t["20% Month Screen"] == "Yes"))
    screen = t[any_screen][SCREEN_COLS].copy()
    screen.insert(0, "Date", day)
    screen_hist.append(screen)

    if as_of in rs_dates:
        sec = build_groups(t, ok, ["Sector"])
        ind = build_groups(t, ok, ["Industry Key", "Sector", "Industry"])

        s = sec[["Sector", "Stocks", "% Within 20% of High", "RS 1Y", "Rank",
                 "RS 3M", "RS 3M Rank"]].copy()
        s = s.rename(columns={"Rank": "Rank 1Y", "RS 3M Rank": "Rank 3M"})
        s.insert(0, "Date", day)
        sector_hist.append(s)

        i = ind[["Industry Key", "Sector", "Industry", "Stocks", "% Within 20% of High",
                 "RS 1Y", "Rank", "RS 3M", "RS 3M Rank"]].copy()
        i = i.rename(columns={"Rank": "Rank 1Y", "RS 3M Rank": "Rank 3M"})
        i.insert(0, "Date", day)
        industry_hist.append(i)

        st = t[ok][["Symbol", "Company Name", "Sector", "Industry", "Within 20% of High",
                    "RS 1Y", "RS 1Y Rank", "RS 3M", "RS 3M Rank"]].copy()
        st.insert(0, "Date", day)
        stock_hist.append(st)

        group_hist.append(build_group_performance(t, ok, day))

# ---------------------------------------------------------------------
# 5b. Weekly ranking history (one snapshot per week, last 5 weeks)
# ---------------------------------------------------------------------
weekly_sector_frames, weekly_industry_frames, weekly_basic_frames = [], [], []
for as_of in weekly_dates:
    t_w, ok_w = get_stocks(as_of)
    sec_w = build_groups(t_w, ok_w, ["Sector"])
    ind_w = build_groups(t_w, ok_w, ["Industry Key", "Sector", "Industry"])
    week_end = pd.Timestamp(as_of).date().isoformat()

    s = sec_w[["Sector", "Stocks", "% Within 20% of High", "RS 1Y", "Rank",
               "RS 3M", "RS 3M Rank", "Median Stock RS 3M", "Median Stock RS 1Y"]].copy()
    s = s.rename(columns={"Rank": "Rank 1Y", "RS 3M Rank": "Rank 3M"})
    s.insert(0, "Week ending", week_end)
    weekly_sector_frames.append(s)

    i = ind_w[["Industry Key", "Sector", "Industry", "Stocks", "% Within 20% of High",
               "RS 1Y", "Rank", "RS 3M", "RS 3M Rank",
               "Median Stock RS 3M", "Median Stock RS 1Y"]].copy()
    i = i.rename(columns={"Rank": "Rank 1Y", "RS 3M Rank": "Rank 3M"})
    i.insert(0, "Week ending", week_end)
    weekly_industry_frames.append(i)

    bas_w = build_groups(t_w, ok_w, BASIC_KEYS)
    b = bas_w[BASIC_KEYS + ["Stocks", "% Within 20% of High", "RS 1Y", "Rank", "RS 3M", "RS 3M Rank",
                            "Median Stock RS 3M", "Median Stock RS 1Y"]].copy()
    b = b.rename(columns={"Rank": "Rank 1Y", "RS 3M Rank": "Rank 3M"})
    b.insert(0, "Week ending", week_end)
    weekly_basic_frames.append(b)

# ---------------------------------------------------------------------
# 5c. Latest day: groups, setup score, persistence, scorecard
# ---------------------------------------------------------------------
latest_stocks, latest_ok = get_stocks(as_of_dates[-1])
latest_sectors = build_groups(latest_stocks, latest_ok, ["Sector"])
latest_industries = build_groups(latest_stocks, latest_ok, ["Industry Key", "Sector", "Industry"])
latest_basic = build_groups(latest_stocks, latest_ok, BASIC_KEYS)
add_setup_score(latest_stocks, latest_ok, latest_industries, latest_sectors)
add_fin_score(latest_stocks, latest_ok)
latest_stocks["Days Top RS (21D)"] = latest_stocks["Symbol"].map(lambda s: persist_top.get(s, 0))
latest_stocks["Days Stage 2 (21D)"] = latest_stocks["Symbol"].map(lambda s: persist_s2.get(s, 0))
latest_day = pd.Timestamp(as_of_dates[-1]).date().isoformat()
update_picks_log(latest_stocks, latest_day, latest_industries, latest_sectors)

# ---------------------------------------------------------------------
# 6. Save the files
# ---------------------------------------------------------------------
latest_stocks[STOCK_COLS].sort_values("Setup Score", ascending=False,
                                      na_position="last").to_csv("stocks_rs.csv", index=False)
latest_sectors[SECTOR_COLS].to_csv("sectors_rs.csv", index=False)
latest_industries[INDUSTRY_COLS].to_csv("industries_rs.csv", index=False)
latest_basic[BASIC_COLS].to_csv("basic_industries_rs.csv", index=False)
pd.concat(stock_hist).to_csv("history_stocks.csv", index=False)
pd.concat(sector_hist).to_csv("history_sectors.csv", index=False)
pd.concat(industry_hist).to_csv("history_industries.csv", index=False)
pd.concat(screen_hist).to_csv("screen_history.csv", index=False)
pd.concat(weekly_sector_frames).to_csv("weekly_sectors.csv", index=False)
pd.concat(weekly_industry_frames).to_csv("weekly_industries.csv", index=False)
pd.concat(weekly_basic_frames).to_csv("weekly_basic_industries.csv", index=False)
pd.DataFrame(regime_hist).to_csv("market_regime.csv", index=False)

# Stock rank history: RS 1Y rank among eligible stocks now and 1 to 4 weeks (5 sessions each) ago
rank_cols = {"": 0, " 1W ago": 5, " 2W ago": 10, " 3W ago": 15, " 4W ago": 20}
rank_out = latest_stocks.loc[latest_ok, ["Symbol", "RS 1Y Rank"]].set_index("Symbol")
rank_out = rank_out.rename(columns={"RS 1Y Rank": "Rank 1Y"})
for label, back in rank_cols.items():
    if label == "":
        continue
    pos = len(as_of_dates) - 1 - back
    if pos < 0:
        rank_out["Rank 1Y" + label] = pd.NA
        continue
    t_k, _ = get_stocks(as_of_dates[pos])
    rank_out["Rank 1Y" + label] = t_k.set_index("Symbol")["RS 1Y Rank"].reindex(rank_out.index)
rank_out.reset_index().to_csv("stock_ranks.csv", index=False)

# When this run finished and which trading day it covers (the page warns if this is old)
try:
    previous_run = pd.read_csv("last_run.csv", dtype=str).iloc[0].to_dict()
except Exception:
    previous_run = {}
expected_text = EXPECTED_DAY.date().isoformat()
try:
    attempts = int(float(previous_run.get("Attempts", 0))) + 1 if previous_run.get("Expected day") == expected_text else 1
except Exception:
    attempts = 1
latest_ts = pd.Timestamp(latest_day)
with_latest = sum(1 for df in price_data.values() if df.index.max() >= latest_ts)
coverage = round(100 * with_latest / max(len(price_data), 1), 1)
if latest_day >= expected_text:
    run_note = "OK" if coverage >= 90 else f"Only {coverage}% of stocks have {latest_day} so far"
else:
    run_note = (f"No {expected_text} prices yet: Yahoo had {YAHOO_HAD_LATEST} stocks, "
                f"NSE file added {NSE_ADDED} (market holiday or data delay)")
print("Run summary:", run_note)
pd.DataFrame([{"Run finished (IST)": ist_now().strftime("%Y-%m-%d %H:%M"),
               "Data as of": latest_day,
               "Run started (IST)": RUN_STARTED.strftime("%Y-%m-%d %H:%M"),
               "Expected day": expected_text,
               "Attempts": attempts,
               "Coverage %": coverage,
               "Yahoo had expected day": YAHOO_HAD_LATEST,
               "Added from NSE": NSE_ADDED,
               "Trigger": os.environ.get("GITHUB_EVENT_NAME", "local"),
               "Note": run_note}]).to_csv("last_run.csv", index=False)

group_out = pd.concat(group_hist).round(2)
group_out = group_out.sort_values(["Date", "Level", "Group"])
group_out.to_csv("group_performance.csv", index=False)

# price only, for new listings that do not yet have the 6 days a full row needs
short_rows = []
for sym in sorted(set(meta["Symbol"]) & set(LISTED)):
    df_code = price_data.get(sym + ".NS")
    if df_code is None or not 0 < len(df_code) < MIN_BARS:
        continue
    c = df_code["Close"].astype(float)
    price = float(c.iloc[-1])
    hi, lo = float(df_code["High"].max()), float(df_code["Low"].min())
    short_rows.append({"Symbol": sym, "Price": round(price, 2), "Data as of": df_code.index[-1].date().isoformat(),
                       "Days": len(df_code),
                       "1D %": round((price / float(c.iloc[-2]) - 1) * 100, 2) if len(c) > 1 else "",
                       "% From 52W High": round((price / hi - 1) * 100, 2),
                       "% Above 52W Low": round((price / lo - 1) * 100, 2),
                       "Source": "NSE" if sym in NSE_SOURCED else "Yahoo"})
pd.DataFrame(short_rows, columns=["Symbol", "Price", "Data as of", "Days", "1D %", "% From 52W High",
                                  "% Above 52W Low", "Source"]).to_csv("short_prices.csv", index=False)

no_data = meta.loc[~meta["Yahoo Code"].isin(list(price_data.keys())), "Symbol"]
pd.DataFrame({"Symbols with no price data": no_data.values}).to_csv("failed.csv", index=False)

# Why a stock has no price row (feeds the "waiting for price" note in the IPO tracking tab)
reason_rows = []
for _, srow in latest_stocks[latest_stocks["Price"].isna()].iterrows():
    code = srow["Yahoo Code"]
    df_code = price_data.get(code)
    if df_code is None:
        why, bars, last = "No prices from Yahoo or NSE's daily files yet", 0, ""
    else:
        bars, last = len(df_code), df_code.index.max().date().isoformat()
        if bars < MIN_BARS:
            why = f"Only {bars} day(s) of prices so far (rankings need {MIN_BARS})"
        else:
            why = "Prices are old (last price more than 5 days before the data date)"
    reason_rows.append({"Symbol": srow["Symbol"], "Yahoo Code": code, "Days of prices": bars, "Last price date": last, "Reason": why})
pd.DataFrame(reason_rows, columns=["Symbol", "Yahoo Code", "Days of prices", "Last price date", "Reason"]).to_csv("no_price_reason.csv", index=False)

print("Eligible stocks:", int((latest_stocks["Passes Filters"] == "Yes").sum()))
print("Setup score available:", int(latest_stocks["Setup Score"].notna().sum()))
print("Setup score + Fin available:", int(latest_stocks["Setup Score + Fin"].notna().sum()))
print("Top 20% RS stocks:", int((latest_stocks["Top 20% RS"] == "Yes").sum()))
print("NR4 today:", int((latest_stocks["NR4"] == "Yes").sum()))
print("NR7 today:", int((latest_stocks["NR7"] == "Yes").sum()))
print("Results within 7 days:", int((latest_stocks["Results Soon"] == "Yes").sum()))
print("Market regime:", regime_hist[-1]["Regime"] if regime_hist else "n/a")
print("Weeks of ranking saved:", len(weekly_dates))
print("Group performance rows saved:", len(group_out))
print("Files saved.")
