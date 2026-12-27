"""Weekend market verdict ("Market Quadrant" style): four states and an overall verdict, with weekly history.

Called by breadth.py with the price tables it has already downloaded. Writes (in data/):
  quadrant_daily.csv         raw daily numbers behind every state (about 18 months)
  quadrant_weekly.csv        one row per week: the states, the verdict, the numbers and the plain-words reasons
  quadrant_status.csv        which indices loaded and a note on what was skipped

INPUTS   closes, highs, lows, volumes of all listed stocks (Yahoo, adjusted); a few NSE index tickers (Yahoo).
RULES    see the RULE_TEXT block below; shown on the website too.
EDGES    a day counts only when at least half of the stocks traded; a stock is used for a number only when it has
         enough history for it (10, 20, 50, 200 sessions; 252 for 52-week highs and lows).
         Indices that Yahoo does not return are left out; with fewer than 2 indices the index conditions are ignored.
         Momentum (his own score) is not rebuilt: his formula is not published.
"""
import datetime
import os

import numpy as np
import pandas as pd
import yfinance as yf

import workdir  # noqa: F401  (also makes data/ the working folder when this file is started on its own)

# Index tickers on Yahoo, first one that returns data is used. Names of the Yahoo tickers are not verified from here,
# the status file lists what actually loaded.
INDICES = {
    "Nifty 50": ["^NSEI"],
    "Nifty Bank": ["^NSEBANK"],
    "Nifty Midcap 100": ["NIFTY_MIDCAP_100.NS", "^CNXMIDCAP"],
    "Nifty Smallcap 250": ["NIFTYSMLCAP250.NS", "^CNXSC"],
    "Nifty Next 50": ["^NSMIDCP"],
}
MIN_VALUE_CR = 7.0        # the 4% up/down counts use stocks at or above this 20-day average traded value (as the rest of the site)
MIN_PRICE = 10.0
RUN_DAYS = 3              # "consistently" = the last three sessions
BULL_DAYS = 21            # one month above 50% on the 200-day average = bull market

RULE_TEXT = {
    "Bias": "Based on the share of listed stocks above their 200-day average. Bear: 50% or fewer above it (it falls back to Bear after 3 sessions at or below 50%). "
            "Transitional: more than 50% above it for 3 sessions in a row. Bull: more than 50% above it for 21 sessions (about a month).",
    "Trend": "Uptrend: 52-week net new highs (stocks at a 52-week high minus stocks at a 52-week low) positive on each of the last 3 sessions, more than 50% of stocks "
             "above their 50-day average on each of them, and more than half of the loaded indices above their 50-day average. Downtrend: net new highs negative on each of the last 3 sessions. Otherwise Sideways.",
    "Swing": "Upswing: more than 50% of stocks above their 10-day average on each of the last 3 sessions, the 10-day share above the 20-day share, and more than half of the indices above their 10-day average. "
             "Downswing: 10-day share at or below 50% on each of the last 3 sessions and below the 20-day share. Otherwise Neutral. His private MBI, 4.5R, XP and EM scores are not included.",
    "Breadth": "Five checks: more than 50% of stocks above their 10-day, 20-day and 50-day averages; the 5-day ratio of stocks up 4% or more to stocks down 4% or more at 2.0 or higher; "
               "and more of those 4% up moves than down moves over 5 days. Positive: 4 or 5 checks pass. Negative: 0 or 1. Mixed: 2 or 3. Improving or Worsening: the average of the 10, 20 and 50-day shares "
               "is more than 2 points above or below its value 5 sessions earlier.",
    "Verdict": "Points: Trend 2 (up) / 1 (sideways) / 0 (down); Swing 2 / 1 / 0; Breadth 2 (positive) / 1 (mixed) / 0 (negative); Bias 1 (bull) / 0.5 (transitional) / 0 (bear). "
               "Total 6 to 7: Easy money. 4.5 to 5.5: Tradable. 2 to 4: Hard money. Below 2: No money. This is our own rule, not his.",
}

DAILY_COLS = ["Date", "Stocks counted", "% Above 10 DMA", "% Above 20 DMA", "% Above 50 DMA", "% Above 200 DMA",
              "52W Highs", "52W Lows", "Net New Highs", "Up 4%", "Down 4%", "Indices Loaded",
              "Indices Above 10 DMA", "Indices Above 50 DMA"]
WEEK_COLS = ["Week ending", "Bias", "Trend", "Swing", "Breadth", "Verdict", "Score",
             "% Above 10 DMA", "% Above 20 DMA", "% Above 50 DMA", "% Above 200 DMA", "Days Above 50 On 200 DMA",
             "Net New Highs (last 3)", "Up 4% (5D)", "Down 4% (5D)", "Ratio 5D", "Breadth Checks",
             "Indices Loaded", "Indices Above 10 DMA", "Indices Above 50 DMA",
             "Bias Why", "Trend Why", "Swing Why", "Breadth Why", "Verdict Why"]


def load_indices(start):
    """Download the index tickers. Returns ({name: close series}, status rows)."""
    out, status = {}, []
    for name, codes in INDICES.items():
        got = None
        for code in codes:
            try:
                df = yf.Ticker(code).history(start=start, auto_adjust=True)
                if df is not None and len(df) > 60:
                    idx = pd.to_datetime(df.index)
                    if getattr(idx, "tz", None) is not None:
                        idx = idx.tz_localize(None)
                    s = pd.Series(df["Close"].astype(float).values, index=idx.normalize()).dropna()
                    s = s[~s.index.duplicated(keep="last")]
                    got = (code, s)
                    break
            except Exception:
                continue
        if got:
            out[name] = got[1]
            status.append({"Index": name, "Yahoo Ticker": got[0], "Status": "Loaded", "Last Date": got[1].index[-1].date().isoformat(),
                           "Rows": len(got[1])})
        else:
            status.append({"Index": name, "Yahoo Ticker": "/".join(codes), "Status": "Not loaded", "Last Date": "", "Rows": 0})
    return out, status


def daily_numbers(prices, indices, dates):
    """One row per trading day with the raw numbers."""
    flags = {k: [] for k in ("a10", "a20", "a50", "a200", "hi", "lo", "up", "dn")}
    for code, df in prices.items():
        c = df["Close"].astype(float)
        h = df["High"].astype(float) if "High" in df else c
        l = df["Low"].astype(float) if "Low" in df else c
        v = df["Volume"].astype(float) if "Volume" in df else pd.Series(0.0, index=df.index)
        c = c[~c.index.duplicated(keep="last")]
        h = h.reindex(c.index); l = l.reindex(c.index); v = v.reindex(c.index)
        for n, key in ((10, "a10"), (20, "a20"), (50, "a50"), (200, "a200")):
            m = c.rolling(n, min_periods=n).mean()
            flags[key].append((c > m).astype(float).where(m.notna()).rename(code))
        hi = (h >= h.rolling(252, min_periods=252).max()).astype(float).where(h.rolling(252, min_periods=252).max().notna())
        lo = (l <= l.rolling(252, min_periods=252).min()).astype(float).where(l.rolling(252, min_periods=252).min().notna())
        flags["hi"].append(hi.rename(code)); flags["lo"].append(lo.rename(code))
        ret = c.pct_change()
        value = (c * v).rolling(20, min_periods=20).mean() / 1e7
        ok = (c >= MIN_PRICE) & (value >= MIN_VALUE_CR)
        flags["up"].append(((ret >= 0.04) & ok).astype(float).where(ret.notna()).rename(code))
        flags["dn"].append(((ret <= -0.04) & ok).astype(float).where(ret.notna()).rename(code))
    frame = {k: pd.concat(v, axis=1).reindex(dates) for k, v in flags.items()}

    out = pd.DataFrame(index=dates)
    out["Stocks counted"] = frame["a200"].notna().sum(axis=1)
    for key, col in (("a10", "% Above 10 DMA"), ("a20", "% Above 20 DMA"), ("a50", "% Above 50 DMA"), ("a200", "% Above 200 DMA")):
        out[col] = frame[key].mean(axis=1) * 100
    out["52W Highs"] = frame["hi"].sum(axis=1, min_count=1)
    out["52W Lows"] = frame["lo"].sum(axis=1, min_count=1)
    out["Net New Highs"] = out["52W Highs"] - out["52W Lows"]
    out["Up 4%"] = frame["up"].sum(axis=1, min_count=1)
    out["Down 4%"] = frame["dn"].sum(axis=1, min_count=1)

    i10, i50 = {}, {}
    for name, s in indices.items():
        m10, m50 = s.rolling(10, min_periods=10).mean(), s.rolling(50, min_periods=50).mean()
        i10[name] = (s > m10).astype(float).where(m10.notna()).reindex(dates)
        i50[name] = (s > m50).astype(float).where(m50.notna()).reindex(dates)
    if i10:
        a10, a50 = pd.DataFrame(i10), pd.DataFrame(i50)
        out["Indices Loaded"] = a10.notna().sum(axis=1)
        out["Indices Above 10 DMA"] = a10.sum(axis=1, min_count=1)
        out["Indices Above 50 DMA"] = a50.sum(axis=1, min_count=1)
    else:
        out["Indices Loaded"] = 0
        out["Indices Above 10 DMA"] = np.nan
        out["Indices Above 50 DMA"] = np.nan
    return out


def last_n_all(series, n, test):
    tail = series.dropna().tail(n)
    return len(tail) == n and all(test(x) for x in tail)


def states_for_day(d, upto):
    """d: daily frame; upto: position of the day. Returns the Trend, Swing, Breadth states and numbers (Bias is a running state)."""
    w = d.iloc[: upto + 1]
    row = w.iloc[-1]
    n_idx = row["Indices Loaded"]
    use_idx = n_idx >= 2

    def idx_ok(col, k=RUN_DAYS):
        if not use_idx:
            return True
        tail = w.tail(k)
        return bool(((tail[col] / tail["Indices Loaded"].replace(0, np.nan)) > 0.5).all())

    nnh3 = w["Net New Highs"].tail(RUN_DAYS)
    p50_3 = w["% Above 50 DMA"].tail(RUN_DAYS)
    p10_3 = w["% Above 10 DMA"].tail(RUN_DAYS)
    up_trend = len(nnh3.dropna()) == RUN_DAYS and (nnh3 > 0).all() and (p50_3 > 50).all() and idx_ok("Indices Above 50 DMA")
    down_trend = len(nnh3.dropna()) == RUN_DAYS and (nnh3 < 0).all()
    trend = "Uptrend" if up_trend else "Downtrend" if down_trend else "Sideways"

    up_swing = len(p10_3.dropna()) == RUN_DAYS and (p10_3 > 50).all() and row["% Above 10 DMA"] > row["% Above 20 DMA"] and idx_ok("Indices Above 10 DMA")
    down_swing = len(p10_3.dropna()) == RUN_DAYS and (p10_3 <= 50).all() and row["% Above 10 DMA"] < row["% Above 20 DMA"]
    swing = "Upswing" if up_swing else "Downswing" if down_swing else "Neutral"

    up5 = w["Up 4%"].tail(5).sum()
    dn5 = w["Down 4%"].tail(5).sum()
    ratio5 = up5 / dn5 if dn5 > 0 else (np.inf if up5 > 0 else np.nan)
    checks = [row["% Above 10 DMA"] > 50, row["% Above 20 DMA"] > 50, row["% Above 50 DMA"] > 50,
              (not np.isnan(ratio5)) and ratio5 >= 2.0, up5 > dn5]
    passed = int(sum(bool(x) for x in checks))
    level = "Positive" if passed >= 4 else "Negative" if passed <= 1 else "Mixed"
    avg_now = w[["% Above 10 DMA", "% Above 20 DMA", "% Above 50 DMA"]].iloc[-1].mean()
    avg_prev = w[["% Above 10 DMA", "% Above 20 DMA", "% Above 50 DMA"]].iloc[-6].mean() if len(w) > 5 else np.nan
    change = avg_now - avg_prev if not np.isnan(avg_prev) else np.nan
    direction = "improving" if change > 2 else "worsening" if change < -2 else "steady"
    return {
        "trend": trend, "swing": swing, "breadth": f"{level} & {direction}", "level": level, "passed": passed,
        "up5": up5, "dn5": dn5, "ratio5": ratio5, "nnh3": [x for x in nnh3.tolist()], "change": change,
    }


def run_bias(d):
    """Running Bias state for every day (needs the 200-day share)."""
    state, above, below = None, 0, 0
    out, runs = [], []
    for v in d["% Above 200 DMA"]:
        if np.isnan(v):
            out.append(None); runs.append(0)
            continue
        if v > 50:
            above += 1; below = 0
        else:
            below += 1; above = 0
        if state is None:
            state = "Bear" if v <= 50 else "Transitional"
        if above >= BULL_DAYS:
            state = "Bull"
        elif above >= RUN_DAYS and state == "Bear":
            state = "Transitional"
        elif below >= RUN_DAYS:
            state = "Bear"
        out.append(state); runs.append(above)
    return out, runs


def fmt_n(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0f}"


def weekly_rows(d):
    bias, runs = run_bias(d)
    d = d.copy(); d["_bias"] = bias; d["_run"] = runs
    dates = list(d.index)
    iso = pd.Series([(x.isocalendar()[0], x.isocalendar()[1]) for x in dates], index=dates)
    last_of_week = [dates[i] for i in range(len(dates)) if i == len(dates) - 1 or iso.iloc[i] != iso.iloc[i + 1]]
    rows = []
    for day in last_of_week:
        pos = dates.index(day)
        r = d.iloc[pos]
        if r["_bias"] is None or np.isnan(r["% Above 50 DMA"]) or np.isnan(r["Net New Highs"]):
            continue
        s = states_for_day(d, pos)
        score = {"Uptrend": 2, "Sideways": 1, "Downtrend": 0}[s["trend"]] + {"Upswing": 2, "Neutral": 1, "Downswing": 0}[s["swing"]] \
            + {"Positive": 2, "Mixed": 1, "Negative": 0}[s["level"]] + {"Bull": 1, "Transitional": 0.5, "Bear": 0}[r["_bias"]]
        verdict = "Easy money" if score >= 6 else "Tradable" if score >= 4.5 else "Hard money" if score >= 2 else "No money"
        n_idx = int(r["Indices Loaded"])
        idx_txt = f"; {fmt_n(r['Indices Above 50 DMA'])} of {n_idx} indices above their 50-day average" if n_idx >= 2 else "; indices not used (fewer than 2 loaded)"
        idx10 = f"; {fmt_n(r['Indices Above 10 DMA'])} of {n_idx} indices above their 10-day average" if n_idx >= 2 else ""
        nnh = ", ".join(("+" if x > 0 else "") + fmt_n(x) for x in s["nnh3"])
        ratio_txt = "n/a (no 4% down moves)" if np.isinf(s["ratio5"]) else ("n/a" if np.isnan(s["ratio5"]) else f"{s['ratio5']:.1f}")
        rows.append({
            "Week ending": day.date().isoformat(), "Bias": r["_bias"], "Trend": s["trend"], "Swing": s["swing"], "Breadth": s["breadth"],
            "Verdict": verdict, "Score": score,
            "% Above 10 DMA": round(r["% Above 10 DMA"], 1), "% Above 20 DMA": round(r["% Above 20 DMA"], 1),
            "% Above 50 DMA": round(r["% Above 50 DMA"], 1), "% Above 200 DMA": round(r["% Above 200 DMA"], 1),
            "Days Above 50 On 200 DMA": int(r["_run"]),
            "Net New Highs (last 3)": nnh, "Up 4% (5D)": int(s["up5"]), "Down 4% (5D)": int(s["dn5"]),
            "Ratio 5D": "" if np.isnan(s["ratio5"]) or np.isinf(s["ratio5"]) else round(s["ratio5"], 2),
            "Breadth Checks": s["passed"], "Indices Loaded": n_idx,
            "Indices Above 10 DMA": "" if np.isnan(r["Indices Above 10 DMA"]) else int(r["Indices Above 10 DMA"]),
            "Indices Above 50 DMA": "" if np.isnan(r["Indices Above 50 DMA"]) else int(r["Indices Above 50 DMA"]),
            "Bias Why": f"{r['% Above 200 DMA']:.0f}% of stocks are above their 200-day average; "
                        + (f"it has been above 50% for {int(r['_run'])} sessions in a row." if r["_run"] else "it is at or below 50%."),
            "Trend Why": f"52-week net new highs over the last 3 sessions: {nnh}; {r['% Above 50 DMA']:.0f}% of stocks above their 50-day average" + idx_txt + ".",
            "Swing Why": f"{r['% Above 10 DMA']:.0f}% of stocks above their 10-day average and {r['% Above 20 DMA']:.0f}% above their 20-day average" + idx10 + ".",
            "Breadth Why": f"{s['passed']} of 5 checks pass; over 5 sessions {int(s['up5'])} stocks rose 4% or more against {int(s['dn5'])} that fell 4% or more (ratio {ratio_txt}); "
                           f"the average of the 10, 20 and 50-day shares changed by {'n/a' if np.isnan(s['change']) else format(s['change'], '+.1f')} points in a week.",
            "Verdict Why": f"{score:g} points of 7 (Trend {s['trend']}, Swing {s['swing']}, Breadth {s['level']}, Bias {r['_bias']}).",
        })
    return rows


def build(prices, dates_all):
    """prices: {code: DataFrame with Open/High/Low/Close/Volume}; dates_all: trading days (sorted Timestamps)."""
    start = (dates_all[0] - pd.Timedelta(days=5)).date().isoformat()
    indices, status = load_indices(start)
    d = daily_numbers(prices, indices, pd.DatetimeIndex(dates_all))
    daily = d.reset_index().rename(columns={"index": "Date"})
    daily["Date"] = pd.to_datetime(daily["Date"]).dt.date.astype(str)
    daily[DAILY_COLS].round(1).to_csv("quadrant_daily.csv", index=False)

    new = pd.DataFrame(weekly_rows(d), columns=WEEK_COLS)
    if os.path.exists("quadrant_weekly.csv"):          # keep weeks older than the price window (they cannot be worked out again)
        old = pd.read_csv("quadrant_weekly.csv", dtype=str, keep_default_na=False)
        if len(new):
            old = old[old["Week ending"] < new["Week ending"].min()]
        new = pd.concat([old.reindex(columns=WEEK_COLS), new.astype(str)], ignore_index=True)
    new.to_csv("quadrant_weekly.csv", index=False)
    status.append({"Index": "(note)", "Yahoo Ticker": "", "Status": "Momentum not rebuilt: his score is not published", "Last Date": "", "Rows": len(new)})
    pd.DataFrame(status).to_csv("quadrant_status.csv", index=False)
    print("Quadrant weeks saved:", len(new), "; indices loaded:", sum(1 for s in status if s["Status"] == "Loaded"))
    return new
