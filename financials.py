"""Quarterly financial results for the stocks in stocks.csv, read from NSE's public website feeds.

This is a SEPARATE job from update.py. It only writes these files:
  financials.csv           one line per stock: latest quarter, income, net profit, EPS and growth
  financials_quarters.csv  the last few quarters per stock (what the growth is worked out from)
  results_calendar.csv     board meetings about financial results: recent and upcoming
  financials_status.csv    what this run did (also shown at the top of the Financials tab)
  financials_sample.json   a few raw records from NSE, so field names can be checked

Which stocks are fetched each run:
  1. stocks whose results meeting was in the last RECENT_DAYS days and whose newest quarter is not saved yet
  2. stocks never fetched before (eligible, most traded first), up to BATCH_NEW per run
  3. a slice of the oldest saved stocks, refreshed every REFRESH_AFTER_DAYS days

NSE's feeds are unofficial for this use. They can change, slow down or block cloud servers.
Every failure is caught and written to financials_status.csv; nothing here can stop the daily update.
"""
import datetime
import json
import os
import re
import sys
import time
import traceback
from datetime import timedelta, timezone

import numpy as np
import pandas as pd
import requests

# =====================================================================
# SETTINGS - change only the numbers in this block
# =====================================================================
HOSTS = ["https://www.nseindia.in", "https://www.nseindia.com"]   # NSE has moved to .in; .com redirects
MEETING_BACK_DAYS = 10       # results meetings from this many days ago ...
MEETING_AHEAD_DAYS = 45      # ... to this many days ahead are kept in results_calendar.csv
RECENT_DAYS = 7              # keep trying a stock for this many days after its results meeting
BATCH_NEW = 700              # stocks fetched for the first time per run
BATCH_REFRESH = 150          # old records refreshed per run
REFRESH_AFTER_DAYS = 75      # a saved record older than this is refreshed
NO_DATA_RETRY_DAYS = 30      # a stock NSE had nothing for is tried again after this
TIME_LIMIT_SEC = 45 * 60     # stop fetching after this long (what is done is still saved)
PAUSE_SEC = 0.4              # pause between requests (NSE is rate limited)
MAX_QUARTERS_KEPT = 8
# PAUSED: NSE's older per-stock results feed (results-comparision) stopped at Dec 2024, so the
# figures it returns are out of date. Quarterly figures stay off until the newer filing feed
# (integrated filings with XBRL) is built. The results calendar keeps working.
FETCH_QUARTERLY_FIGURES = False
STOP_AFTER_FAILS = 15        # this many failures in a row = NSE is blocking us; stop politely

SUMMARY_COLS = ["Symbol", "Status", "Checked On", "Quarter End", "Result Date", "Basis",
                "Income (Cr)", "Income YoY %", "Income QoQ %",
                "Net Profit (Cr)", "Profit YoY %", "Profit QoQ %", "Profit Note",
                "EPS", "EPS YoY %", "Quarters"]
QUARTER_COLS = ["Symbol", "Quarter End", "Income (Cr)", "Net Profit (Cr)", "EPS", "Basis"]
CAL_COLS = ["Symbol", "Meeting Date", "Purpose", "Details", "Status"]
STATUS_COLS = ["Run finished (IST)", "Host", "Meetings read", "Results meetings in your list",
               "Fetched this run", "With data", "No data", "Errors", "Stopped early",
               "Meeting fields seen", "Result fields seen", "Note"]

IST = timezone(timedelta(hours=5, minutes=30))
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")


def ist_now():
    return datetime.datetime.now(IST)


def today_ist():
    return ist_now().date()


# ---------------------------------------------------------------------
# Talking to NSE
# ---------------------------------------------------------------------
class NoData(Exception):
    pass


class Nse:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": UA, "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.nseindia.in/get-quotes/equity?symbol=HDFCBANK"})
        self.host = None
        self.warmed = set()
        self.last_error = ""

    def warm(self, host):
        for path in ("/", "/get-quotes/equity?symbol=HDFCBANK"):
            try:
                self.session.get(host + path, timeout=25)
            except Exception as error:
                self.last_error = f"warm-up {host}: {error}"
            time.sleep(0.5)
        self.warmed.add(host)

    def get_json(self, path, params=None, tries=3):
        hosts = [self.host] if self.host else list(HOSTS)     # once a host works, stay on it
        for host in hosts:
            if host not in self.warmed:
                self.warm(host)
            for attempt in range(tries):
                try:
                    reply = self.session.get(host + path, params=params, timeout=30)
                except Exception as error:
                    self.last_error = f"{host}{path}: {error}"
                    time.sleep(2 * (attempt + 1))
                    continue
                if reply.status_code == 404:
                    raise NoData(f"HTTP 404 {path}")
                if reply.status_code == 200:
                    try:
                        data = reply.json()
                    except ValueError:
                        self.last_error = f"{host}{path}: reply was not JSON (blocked?)"
                        self.warm(host)
                        time.sleep(2 * (attempt + 1))
                        continue
                    self.host = host
                    return data
                self.last_error = f"{host}{path}: HTTP {reply.status_code}"
                if reply.status_code in (401, 403):
                    self.warm(host)
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(self.last_error or "request failed")


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------
def as_list(data):
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "Data", "rows", "meetings", "result"):
            if isinstance(data.get(key), list):
                return data[key]
        for value in data.values():
            if isinstance(value, list):
                return value
    return []


def pick_key(keys, names, contains=None):
    low = {str(k).lower(): k for k in keys}
    for name in names:
        if name.lower() in low:
            return low[name.lower()]
    if contains:
        for k in keys:
            if contains in str(k).lower():
                return k
    return None


def to_float(value):
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip().replace(",", "")
    if text in ("", "-", "--", "NA", "N.A.", "null", "None"):
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def to_date(value):
    if value is None or str(value).strip() in ("", "-"):
        return pd.NaT
    ts = pd.to_datetime(str(value).strip(), dayfirst=True, errors="coerce")
    return ts.normalize() if pd.notna(ts) else pd.NaT


def prev_quarter_end(day):
    """Latest calendar quarter end strictly before this date."""
    ends = []
    for year in (day.year - 1, day.year):
        for month, d in ((3, 31), (6, 30), (9, 30), (12, 31)):
            ends.append(datetime.date(year, month, d))
    return max(e for e in ends if e < day)


# ---------------------------------------------------------------------
# Board meetings (results calendar)
# ---------------------------------------------------------------------
def fetch_meetings(nse, universe, today):
    start = today - timedelta(days=MEETING_BACK_DAYS)
    end = today + timedelta(days=MEETING_AHEAD_DAYS)
    data = nse.get_json("/api/corporate-board-meetings", {
        "index": "equities", "from_date": start.strftime("%d-%m-%Y"), "to_date": end.strftime("%d-%m-%Y")})
    rows = [r for r in as_list(data) if isinstance(r, dict)]
    keys = []
    for r in rows[:200]:
        for k in r:
            if k not in keys:
                keys.append(k)
    k_sym = pick_key(keys, ["bm_symbol", "symbol", "sym"], "symbol")
    k_date = pick_key(keys, ["bm_date", "meetingDate", "date"], "date")
    k_purpose = pick_key(keys, ["bm_purpose", "purpose"], "purpose")
    k_desc = pick_key(keys, ["bm_desc", "description", "desc"], "desc")
    out = []
    for r in rows:
        sym = str(r.get(k_sym, "")).strip().upper() if k_sym else ""
        day = to_date(r.get(k_date)) if k_date else pd.NaT
        purpose = str(r.get(k_purpose, "") or "").strip() if k_purpose else ""
        desc = str(r.get(k_desc, "") or "").strip() if k_desc else ""
        if sym not in universe or pd.isna(day):
            continue
        if not re.search(r"result", purpose + " " + desc, re.I):
            continue
        out.append({"Symbol": sym, "Meeting Date": day.date(), "Purpose": purpose, "Details": desc[:300]})
    cal = pd.DataFrame(out, columns=CAL_COLS[:4]).drop_duplicates(["Symbol", "Meeting Date"])
    sample = rows[:2]
    return cal, keys, len(rows), sample


# ---------------------------------------------------------------------
# Quarterly results for one stock
# ---------------------------------------------------------------------
def basis_of(row):
    for value in row.values():
        if isinstance(value, str):
            if re.search(r"non[- ]?consolidated|standalone", value, re.I):
                return "Standalone"
            if re.search(r"consolidated", value, re.I):
                return "Consolidated"
    return "Unknown"


def parse_quarters(data):
    """Rows of the results-comparison feed -> list of dicts (income and profit in rupees crore)."""
    rows = [r for r in as_list(data.get("resCmpData") if isinstance(data, dict) else data) if isinstance(r, dict)]
    if not rows:
        return [], []
    keys = list(rows[0].keys())
    k_qe = pick_key(keys, ["re_to_dt", "toDate", "to_date"], "to_dt")
    k_inc = pick_key(keys, ["re_total_inc", "re_income_inc", "re_net_sale", "re_sales"], "total_inc")
    k_pat = pick_key(keys, ["re_net_profit", "re_pro_loss_aft_tax", "re_profit_after_tax"], "net_profit")
    eps_keys = [k for k in keys if "eps" in str(k).lower()]
    k_eps = next((k for k in eps_keys if "basic" in str(k).lower()), eps_keys[0] if eps_keys else None)
    out = []
    for r in rows:
        qe = to_date(r.get(k_qe)) if k_qe else pd.NaT
        if pd.isna(qe):
            continue
        out.append({
            "qe": qe,
            "income": to_float(r.get(k_inc)) / 100 if k_inc else np.nan,      # lakh -> crore
            "profit": to_float(r.get(k_pat)) / 100 if k_pat else np.nan,
            "eps": to_float(r.get(k_eps)) if k_eps else np.nan,
            "basis": basis_of(r)})
    return out, keys


def best_basis_rows(quarters):
    """One row per quarter, all on the same basis (consolidated if the newest quarter has it)."""
    if not quarters:
        return []
    newest = max(q["qe"] for q in quarters)
    bases = {q["basis"] for q in quarters if q["qe"] == newest}
    for choice in ("Consolidated", "Standalone", "Unknown"):
        if choice in bases:
            chosen = choice
            break
    by_qe = {}
    for q in quarters:
        if q["basis"] == chosen:
            by_qe[q["qe"]] = q          # a later row for the same quarter replaces an earlier one
    return [by_qe[k] for k in sorted(by_qe, reverse=True)][:MAX_QUARTERS_KEPT]


def growth(now_value, then_value):
    if pd.isna(now_value) or pd.isna(then_value) or then_value <= 0:
        return np.nan
    return round((now_value / then_value - 1) * 100, 1)


def partner(quarters, latest, low_days, high_days):
    for q in quarters:
        gap = (latest["qe"] - q["qe"]).days
        if low_days <= gap <= high_days:
            return q
    return None


def summarise(sym, quarters, checked_on):
    rows = best_basis_rows(quarters)
    if not rows:
        return None
    latest = rows[0]
    yoy = partner(rows, latest, 350, 380)
    qoq = partner(rows, latest, 80, 100)
    note = ""
    if yoy is not None and pd.notna(latest["profit"]) and pd.notna(yoy["profit"]):
        if yoy["profit"] <= 0 < latest["profit"]:
            note = "Turnaround"
        elif latest["profit"] <= 0 < yoy["profit"]:
            note = "Fell to loss"
        elif latest["profit"] <= 0 and yoy["profit"] <= 0:
            note = "Loss"
    return {
        "Symbol": sym, "Status": "OK", "Checked On": checked_on.isoformat(),
        "Quarter End": latest["qe"].date().isoformat(), "Result Date": "", "Basis": rows[0]["basis"],
        "Income (Cr)": round(latest["income"], 2) if pd.notna(latest["income"]) else np.nan,
        "Income YoY %": growth(latest["income"], yoy["income"]) if yoy else np.nan,
        "Income QoQ %": growth(latest["income"], qoq["income"]) if qoq else np.nan,
        "Net Profit (Cr)": round(latest["profit"], 2) if pd.notna(latest["profit"]) else np.nan,
        "Profit YoY %": growth(latest["profit"], yoy["profit"]) if yoy else np.nan,
        "Profit QoQ %": growth(latest["profit"], qoq["profit"]) if qoq else np.nan,
        "Profit Note": note,
        "EPS": round(latest["eps"], 2) if pd.notna(latest["eps"]) else np.nan,
        "EPS YoY %": growth(latest["eps"], yoy["eps"]) if yoy else np.nan,
        "Quarters": len(rows)}, rows


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def read_csv_safe(path, columns):
    try:
        df = pd.read_csv(path, dtype=str).fillna("")
        for col in columns:
            if col not in df.columns:
                df[col] = ""
        return df[columns]
    except Exception:
        return pd.DataFrame(columns=columns)


def write_status(values):
    row = {c: values.get(c, "") for c in STATUS_COLS}
    row["Run finished (IST)"] = ist_now().strftime("%Y-%m-%d %H:%M")
    pd.DataFrame([row], columns=STATUS_COLS).to_csv("financials_status.csv", index=False)


def main():
    started = time.time()
    today = today_ist()
    status = {"Note": ""}
    stocks = pd.read_csv("stocks.csv")
    stocks.columns = [c.strip() for c in stocks.columns]
    universe = {str(s).strip().upper() for s in stocks["Symbol"]}

    # Priority for first-time fetches: eligible stocks first, most traded first
    priority = {}
    try:
        rs = pd.read_csv("stocks_rs.csv")
        rs["_elig"] = (rs["Passes Filters"] == "Yes").astype(int)
        rs["_val"] = pd.to_numeric(rs["Avg Value (Cr, 20D)"], errors="coerce").fillna(0)
        rs = rs.sort_values(["_elig", "_val"], ascending=False)
        priority = {str(s).upper(): i for i, s in enumerate(rs["Symbol"])}
    except Exception:
        pass

    old = read_csv_safe("financials.csv", SUMMARY_COLS).set_index("Symbol")
    old_q = read_csv_safe("financials_quarters.csv", QUARTER_COLS)
    nse = Nse()

    # 1. Results calendar
    cal = pd.DataFrame(columns=CAL_COLS[:4])
    sample = {"meetings": [], "results": None}
    try:
        cal, mkeys, n_meetings, msample = fetch_meetings(nse, universe, today)
        status["Meetings read"] = n_meetings
        status["Meeting fields seen"] = " ".join(map(str, mkeys))[:300]
        sample["meetings"] = msample
        status["Results meetings in your list"] = len(cal)
        if n_meetings and not len(cal):
            status["Note"] += "Meetings were read but none matched your stocks or the word 'result'. "
    except Exception as error:
        status["Note"] += f"Results calendar failed: {error}. "
        print("Results calendar failed:", error)

    if len(cal):
        cal["Status"] = cal["Meeting Date"].map(
            lambda d: "Upcoming" if d > today else ("Today" if d == today else "Held"))
        cal.sort_values(["Meeting Date", "Symbol"]).to_csv("results_calendar.csv", index=False)
    else:
        pd.DataFrame(columns=CAL_COLS).to_csv("results_calendar.csv", index=False)

    last_meeting = {}
    if len(cal):
        held = cal[cal["Meeting Date"] <= today]
        for sym, grp in held.groupby("Symbol"):
            last_meeting[sym] = grp["Meeting Date"].max()

    # 2. Decide whom to fetch
    due, new, refresh = [], [], []
    for sym, day in last_meeting.items():
        if (today - day).days <= RECENT_DAYS:
            have = old["Quarter End"].get(sym, "") if sym in old.index else ""
            if not have or have < prev_quarter_end(day).isoformat():
                due.append(sym)
    for sym in sorted(universe, key=lambda s: priority.get(s, 10 ** 6)):
        if sym in old.index:
            status_text = old.at[sym, "Status"]
            checked = pd.to_datetime(old.at[sym, "Checked On"], errors="coerce")
            age = (pd.Timestamp(today) - checked).days if pd.notna(checked) else 9999
            if status_text == "OK" and age > REFRESH_AFTER_DAYS:
                refresh.append((age, sym))
            elif status_text == "No data" and age > NO_DATA_RETRY_DAYS:
                refresh.append((age, sym))
        else:
            new.append(sym)
    refresh = [s for _, s in sorted(refresh, reverse=True)][:BATCH_REFRESH]
    plan, seen = [], set()
    if not FETCH_QUARTERLY_FIGURES:
        due, new, refresh = [], [], []
        status["Note"] += "Quarterly figures are paused (NSE's older results feed is out of date); only the results calendar is updated. "
    for sym in due + new[:BATCH_NEW] + refresh:
        if sym not in seen:
            seen.add(sym)
            plan.append(sym)
    print(f"Plan: {len(due)} due after results, {min(len(new), BATCH_NEW)} new (of {len(new)} waiting), {len(refresh)} refresh")

    # 3. Fetch
    new_rows, new_quarters = {}, []
    counts = {"ok": 0, "nodata": 0, "errors": 0}
    fails_in_row, first_error, stopped, attempted = 0, "", "", 0
    result_keys = ""
    for sym in plan:
        if time.time() - started > TIME_LIMIT_SEC:
            stopped = "time limit"
            break
        attempted += 1
        try:
            data = nse.get_json("/api/results-comparision", {"symbol": sym})
            quarters, keys = parse_quarters(data)
            if keys and not result_keys:
                result_keys = " ".join(map(str, keys))
                sample["results"] = {"symbol": sym, "reply": json.loads(json.dumps(data, default=str))}
            summary = summarise(sym, quarters, today)
            if summary is None:
                new_rows[sym] = {"Symbol": sym, "Status": "No data", "Checked On": today.isoformat()}
                counts["nodata"] += 1
            else:
                row, rows = summary
                if sym in last_meeting:
                    row["Result Date"] = last_meeting[sym].isoformat()
                elif sym in old.index:
                    row["Result Date"] = old.at[sym, "Result Date"]
                new_rows[sym] = row
                for q in rows:
                    new_quarters.append({"Symbol": sym, "Quarter End": q["qe"].date().isoformat(),
                                         "Income (Cr)": round(q["income"], 2) if pd.notna(q["income"]) else "",
                                         "Net Profit (Cr)": round(q["profit"], 2) if pd.notna(q["profit"]) else "",
                                         "EPS": round(q["eps"], 2) if pd.notna(q["eps"]) else "",
                                         "Basis": q["basis"]})
                counts["ok"] += 1
            fails_in_row = 0
        except NoData:
            new_rows[sym] = {"Symbol": sym, "Status": "No data", "Checked On": today.isoformat()}
            counts["nodata"] += 1
            fails_in_row = 0
        except Exception as error:
            counts["errors"] += 1
            fails_in_row += 1
            first_error = first_error or f"{sym}: {error}"
            if fails_in_row >= STOP_AFTER_FAILS:
                stopped = "NSE kept refusing requests"
                break
        time.sleep(PAUSE_SEC)

    # 4. Save
    records = {sym: row.to_dict() for sym, row in old.iterrows()}
    for sym, row in new_rows.items():
        base = {c: "" for c in SUMMARY_COLS if c != "Symbol"}
        base.update({k: v for k, v in row.items() if k != "Symbol"})
        records[sym] = base
    merged = pd.DataFrame.from_dict(records, orient="index", columns=[c for c in SUMMARY_COLS if c != "Symbol"])
    merged.index.name = "Symbol"
    merged = merged.reset_index()
    merged = merged[merged["Symbol"].isin(universe)]
    merged[SUMMARY_COLS].sort_values("Symbol").to_csv("financials.csv", index=False)

    fetched = {q["Symbol"] for q in new_quarters} | {s for s, r in new_rows.items() if r.get("Status") == "OK"}
    kept_q = old_q[~old_q["Symbol"].isin(fetched)]
    all_q = pd.concat([kept_q, pd.DataFrame(new_quarters, columns=QUARTER_COLS)], ignore_index=True)
    all_q = all_q[all_q["Symbol"].isin(universe)]
    all_q.sort_values(["Symbol", "Quarter End"], ascending=[True, False]).to_csv("financials_quarters.csv", index=False)

    try:
        text = json.dumps(sample, indent=1, default=str)
        open("financials_sample.json", "w", encoding="utf-8").write(text[:12000])
    except Exception:
        pass

    status.update({"Host": nse.host or "none worked", "Fetched this run": attempted,
                   "With data": counts["ok"], "No data": counts["nodata"], "Errors": counts["errors"],
                   "Stopped early": stopped, "Result fields seen": result_keys[:300]})
    if first_error:
        status["Note"] += f"First error: {first_error[:200]}. "
    if nse.last_error and not nse.host:
        status["Note"] += f"Last connection problem: {nse.last_error[:200]}. "
    write_status(status)
    print("Status:", {k: v for k, v in status.items() if k not in ("Meeting fields seen", "Result fields seen")})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        traceback.print_exc()
        try:
            write_status({"Note": f"Run failed: {error}"[:300]})
        except Exception:
            pass
    sys.exit(0)
