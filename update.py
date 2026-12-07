import datetime
import os
import time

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
MIN_GROUP_SIZE = 4           # sectors/industries with fewer eligible stocks are ignored
HISTORY_DAYS = 5             # trading days of RS and group history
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
CIRCUIT_TOLERANCE_PCT = 0.15 # "at circuit" if the close is within this % of the limit

# Market regime rules (percent of eligible stocks, and advance/decline ratio for 1 week)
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

# Scorecard
BEST_N = 20                  # picks recorded each night
PICK_DAYS = 21               # trading days each pick is judged over

MARKET_INFO_LIMIT_SEC = 1800
RESULTS_LOOKUP_LIMIT_SEC = 1200
CHUNK = 100                  # stocks per download batch
CIRCUIT_FILE = "circuits.csv"
PICKS_FILE = "picks_log.csv"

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
            "Price Band %", "Upper Circuit", "Lower Circuit", "At Circuit",
            "Next Results", "Results Soon"]
STOCK_COLS = BASE_STOCK_COLS + TREND_COLS + SCREEN_TREND_COLS + EXTRA_COLS + NEW_COLS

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

GROUP_PERF_COLS = (["Date", "Level", "Key", "Group", "Sector", "Industry", "Stocks"]
                   + [f"Median {p} %" for p in GROUP_RETURNS]
                   + ["% Within 20% of High", "% Within 20% of 3M High"])


def positive_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if np.isfinite(number) and number > 0:
        return number
    return None


def load_circuits():
    if not os.path.exists(CIRCUIT_FILE):
        print("circuits.csv not found. Circuit columns will be blank.")
        return {}
    c = pd.read_csv(CIRCUIT_FILE, dtype=str)
    c.columns = [x.strip() for x in c.columns]
    bands = {}
    for _, row in c.iterrows():
        sym = str(row.get("Symbol", "")).strip().upper()
        band = positive_number(str(row.get("Band %", "")).replace("%", "").strip())
        if sym and sym != "NAN" and band:
            bands[sym + ".NS"] = band
    print(f"Circuit bands loaded for {len(bands)} stocks")
    return bands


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
meta = meta.drop_duplicates(subset="Symbol").reset_index(drop=True)
meta["Yahoo Code"] = meta["Symbol"] + ".NS"
codes = meta["Yahoo Code"].tolist()
CIRCUIT = load_circuits()


# ---------------------------------------------------------------------
# 2. Download two years of daily prices
# ---------------------------------------------------------------------
def clean(df):
    df = df.copy()
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    return df.dropna(subset=["Close"])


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
    return shares, mcap


SHARES, MCAP_NOW = {}, {}
started = time.time()
print("Fetching share counts and market caps")
for code in price_data:
    if time.time() - started > MARKET_INFO_LIMIT_SEC:
        print("Time limit reached for market data; the rest will be left blank.")
        break
    shares, mcap = fetch_market_info(code)
    if shares:
        SHARES[code] = shares
    if mcap:
        MCAP_NOW[code] = mcap
    time.sleep(0.2)
print(f"Share counts for {len(SHARES)} stocks; market caps for {len(MCAP_NOW)} stocks")

# ---------------------------------------------------------------------
# 2c. Next results dates (unofficial free source, may be missing)
# ---------------------------------------------------------------------
RESULTS = {}
started = time.time()
print("Looking up next results dates")
for code in price_data:
    if time.time() - started > RESULTS_LOOKUP_LIMIT_SEC:
        print("Time limit reached for results dates; the rest will be blank.")
        break
    found = next_results_date(code)
    if found is not None:
        RESULTS[code] = found
    time.sleep(0.2)
print(f"Results dates found for {len(RESULTS)} stocks")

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
def stock_row(code, df, as_of):
    d = df[df.index <= as_of]
    if len(d) < 30:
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
    atr_now = float(atr.iloc[-1]) / price * 100 if pd.notna(atr.iloc[-1]) else np.nan
    if len(atr) >= 64 and pd.notna(atr.iloc[-64]):
        atr_past = float(atr.iloc[-64]) / float(close.iloc[-64]) * 100
    else:
        atr_past = np.nan

    # Up-volume vs down-volume over the last 50 days
    chg = close.diff().tail(50)
    vol_tail = volume.tail(50)
    up_vol = float(vol_tail[chg > 0].sum())
    down_vol = float(vol_tail[chg < 0].sum())
    updown = up_vol / down_vol if down_vol > 0 else np.nan

    # Circuit limits from circuits.csv, applied to the previous close
    band = CIRCUIT.get(code, np.nan)
    prev_price = float(close.iloc[-2]) if len(close) > 1 else np.nan
    if pd.notna(band) and pd.notna(prev_price):
        upper = prev_price * (1 + band / 100)
        lower = prev_price * (1 - band / 100)
        if price >= upper * (1 - CIRCUIT_TOLERANCE_PCT / 100):
            at_circuit = "Upper"
        elif price <= lower * (1 + CIRCUIT_TOLERANCE_PCT / 100):
            at_circuit = "Lower"
        else:
            at_circuit = "No"
    else:
        upper = lower = np.nan
        at_circuit = ""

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
        "50 DMA": round(sma50, 2),
        "150 DMA": round(sma150, 2),
        "200 DMA": round(sma200, 2),
        "% Above 50 DMA": round((price / sma50 - 1) * 100, 2) if pd.notna(sma50) else np.nan,
        "Above 50 DMA": "Yes" if price > sma50 else "No",
        "Above 200 DMA": "Yes" if price > sma200 else "No",
        "50 Above 200": "Yes" if sma50 > sma200 else "No",
        "200 DMA Rising": "Yes" if sma200 > sma200_past else "No",
        "Volume Ratio 5D/50D": round(vol_ratio, 2),
        "Market Cap (Cr)": round(mcap_cr, 0),
        "Days Since 3M High": days_since_3m,
        "New 52W High (5D)": new_high_5d,
        "ATR % (14D)": round(atr_now, 2),
        "ATR % 3M Ago": round(atr_past, 2),
        "Up/Down Vol (50D)": round(updown, 2),
        "Price Band %": band,
        "Upper Circuit": round(upper, 2),
        "Lower Circuit": round(lower, 2),
        "At Circuit": at_circuit,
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
                "Avg Value (Cr, 20D)", "52W Low", "% Above 52W Low", "50 DMA",
                "150 DMA", "200 DMA", "Volume Ratio 5D/50D", "Market Cap (Cr)",
                "% Above 50 DMA", "Days Since 3M High", "ATR % (14D)", "ATR % 3M Ago",
                "Up/Down Vol (50D)", "Price Band %", "Upper Circuit", "Lower Circuit"]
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
    frames = []
    for level in ["Sector", "Industry"]:
        keys = ["Sector"] if level == "Sector" else ["Sector", "Industry"]
        agg = {"Stocks": ("Symbol", "count"), "Near": ("Near", "sum"), "Near3": ("Near3", "sum")}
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


def add_setup_score(t, ok, ind):
    group_rs = ind.set_index("Industry Key")["RS 1Y"]
    group_part = t["Industry Key"].map(group_rs).fillna(50)
    rs_part = 0.5 * t["RS 1Y"] + 0.5 * t["RS 3M"]
    near_part = (0.5 * (100 + t["% From 52W High"] * 5).clip(0, 100)
                 + 0.5 * (100 + t["% From 3M High"] * 5).clip(0, 100))
    trend_count = sum((t[c] == "Yes").astype(float)
                      for c in ["Above 50 DMA", "Above 200 DMA", "50 Above 200", "200 DMA Rising"])
    trend_part = trend_count / 4 * 100
    score = (SCORE_RS * rs_part + SCORE_NEAR_HIGH * near_part
             + SCORE_TREND * trend_part + SCORE_GROUP * group_part)
    t["Setup Score"] = np.where(ok, score.round(1), np.nan)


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


def update_picks_log(latest, day):
    picks = latest.loc[latest["Setup Score"].notna()].nlargest(BEST_N, "Setup Score")
    new = pd.DataFrame({
        "Date": day,
        "Symbol": picks["Symbol"].values,
        "Company Name": picks["Company Name"].values,
        "Setup Score": picks["Setup Score"].values,
        "Price": picks["Price"].values,
        "Return 21D %": np.nan,
        "Benchmark 21D %": np.nan,
    })
    if os.path.exists(PICKS_FILE):
        old = pd.read_csv(PICKS_FILE, dtype={"Date": str, "Symbol": str})
        old = old[old["Date"] != day]
        log = pd.concat([old, new], ignore_index=True)
    else:
        log = new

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
    log.to_csv(PICKS_FILE, index=False)
    print(f"Scorecard: {len(new)} picks added today; {filled} older picks judged")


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
weekly_sector_frames, weekly_industry_frames = [], []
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

# ---------------------------------------------------------------------
# 5c. Latest day: groups, setup score, persistence, scorecard
# ---------------------------------------------------------------------
latest_stocks, latest_ok = get_stocks(as_of_dates[-1])
latest_sectors = build_groups(latest_stocks, latest_ok, ["Sector"])
latest_industries = build_groups(latest_stocks, latest_ok, ["Industry Key", "Sector", "Industry"])
add_setup_score(latest_stocks, latest_ok, latest_industries)
latest_stocks["Days Top RS (21D)"] = latest_stocks["Symbol"].map(lambda s: persist_top.get(s, 0))
latest_stocks["Days Stage 2 (21D)"] = latest_stocks["Symbol"].map(lambda s: persist_s2.get(s, 0))
latest_day = pd.Timestamp(as_of_dates[-1]).date().isoformat()
update_picks_log(latest_stocks, latest_day)

# ---------------------------------------------------------------------
# 6. Save the files
# ---------------------------------------------------------------------
latest_stocks[STOCK_COLS].sort_values("Setup Score", ascending=False,
                                      na_position="last").to_csv("stocks_rs.csv", index=False)
latest_sectors[SECTOR_COLS].to_csv("sectors_rs.csv", index=False)
latest_industries[INDUSTRY_COLS].to_csv("industries_rs.csv", index=False)
pd.concat(stock_hist).to_csv("history_stocks.csv", index=False)
pd.concat(sector_hist).to_csv("history_sectors.csv", index=False)
pd.concat(industry_hist).to_csv("history_industries.csv", index=False)
pd.concat(screen_hist).to_csv("screen_history.csv", index=False)
pd.concat(weekly_sector_frames).to_csv("weekly_sectors.csv", index=False)
pd.concat(weekly_industry_frames).to_csv("weekly_industries.csv", index=False)
pd.DataFrame(regime_hist).to_csv("market_regime.csv", index=False)

group_out = pd.concat(group_hist).round(2)
group_out = group_out.sort_values(["Date", "Level", "Group"])
group_out.to_csv("group_performance.csv", index=False)

no_data = meta.loc[~meta["Yahoo Code"].isin(list(price_data.keys())), "Symbol"]
pd.DataFrame({"Symbols with no price data": no_data.values}).to_csv("failed.csv", index=False)

print("Eligible stocks:", int((latest_stocks["Passes Filters"] == "Yes").sum()))
print("Setup score available:", int(latest_stocks["Setup Score"].notna().sum()))
print("Top 20% RS stocks:", int((latest_stocks["Top 20% RS"] == "Yes").sum()))
print("Stocks at circuit limit:", int(latest_stocks["At Circuit"].isin(["Upper", "Lower"]).sum()))
print("Results within 7 days:", int((latest_stocks["Results Soon"] == "Yes").sum()))
print("Market regime:", regime_hist[-1]["Regime"] if regime_hist else "n/a")
print("Weeks of ranking saved:", len(weekly_dates))
print("Group performance rows saved:", len(group_out))
print("Files saved.")
