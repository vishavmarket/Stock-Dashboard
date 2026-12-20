"""Quarterly financial results for the stocks in stocks.csv, read from NSE's public website feeds.

This is a SEPARATE job from update.py. It only writes these files:
  financials.csv           one line per stock: latest quarter, income, net profit, EPS and growth
  financials_quarters.csv  the quarters each stock's growth is worked out from
  results_calendar.csv     board meetings about financial results: recent and upcoming
  financials_status.csv    what this run did (also shown at the top of the Financials tab)
  financials_sample.json   a few raw records from NSE, so field names can be checked

How the figures are found (NSE "integrated filings", 2025 onwards):
  1. one call lists a company's results filings (quarter, consolidated or standalone, link to XBRL file)
  2. the XBRL file of the newest quarter, the quarter before it and the same quarter a year earlier are read
  3. growth = this quarter / comparison quarter - 1
Which stocks are processed each run: stocks that filed in the last RECENT_DAYS days first, then stocks
never processed (eligible, most traded first), then a slice of the oldest saved ones.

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
import xml.etree.ElementTree as ET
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
RECENT_DAYS = 7              # stocks that filed results in the last this-many days are refreshed first
BATCH_NEW = 1500             # stocks processed for the first time per run (time limit also applies)
BATCH_REFRESH = 150          # old records refreshed per run
REFRESH_AFTER_DAYS = 75      # a saved record older than this is refreshed
NO_DATA_RETRY_DAYS = 30      # a stock NSE had nothing for is tried again after this
TIME_LIMIT_SEC = 60 * 60     # stop fetching after this long (what is done is still saved)
PAUSE_SEC = 0.4              # pause between requests (NSE is rate limited)
MAX_QUARTERS_KEPT = 8
STOP_AFTER_FAILS = 15         # stop early when NSE refuses this many stocks in a row
FETCH_QUARTERLY_FIGURES = True
FILINGS_PATH = "/api/integrated-filing-results"
FILING_TYPE = "Integrated Filing- Financials"

SUMMARY_COLS = ["Symbol", "Status", "Checked On", "Quarter End", "Result Date", "Basis",
                "Income (Cr)", "Income YoY %", "Income QoQ %",
                "Net Profit (Cr)", "Profit YoY %", "Profit QoQ %", "Profit Note",
                "EPS", "EPS YoY %", "Quarters"]
QUARTER_COLS = ["Symbol", "Quarter End", "Basis", "Income (Cr)", "Net Profit (Cr)", "EPS", "Filed"]
CAL_COLS = ["Symbol", "Meeting Date", "Purpose", "Details", "Status"]
STATUS_COLS = ["Run finished (IST)", "Host", "Meetings read", "Results meetings in your list",
               "Fetched this run", "With data", "No data", "Errors", "Stopped early",
               "Meeting fields seen", "Filing fields seen", "Filing basis values", "Filings read", "Filing failures", "Note"]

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


    def get_bytes(self, url, tries=2):
        """Download a file (XBRL) from NSE's archive; tries the other NSE domain if the first fails."""
        urls = [url]
        if ".nseindia.in" in url:
            urls.append(url.replace(".nseindia.in", ".nseindia.com"))
        elif ".nseindia.com" in url:
            urls.append(url.replace(".nseindia.com", ".nseindia.in"))
        for u in urls:
            for attempt in range(tries):
                try:
                    reply = self.session.get(u, timeout=40)
                    if reply.status_code == 200 and len(reply.content) > 200:
                        return reply.content
                    self.last_error = f"{u}: HTTP {reply.status_code}"
                except Exception as error:
                    self.last_error = f"{u}: {error}"
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(self.last_error or "download failed")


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
    text = str(value).strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}", text):          # ISO dates (XBRL) - never swap day and month
        ts = pd.to_datetime(text[:10], format="%Y-%m-%d", errors="coerce")
    else:
        ts = pd.to_datetime(text, dayfirst=True, errors="coerce")
    return ts.normalize() if pd.notna(ts) else pd.NaT


def to_datetime_safe(value):
    text = str(value).strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}", text):
        return pd.to_datetime(text, errors="coerce")
    return pd.to_datetime(text, dayfirst=True, errors="coerce")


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
# Filings (integrated filing feed) and XBRL files
# ---------------------------------------------------------------------
def list_filings(nse, symbol=None, start=None, end=None, max_pages=12):
    out, page = [], 1
    while page <= max_pages:
        params = {"index": "equities", "type": FILING_TYPE, "page": page, "size": 20, "period_ended": "all"}
        if symbol:
            params["symbol"] = symbol
        if start:
            params["from_date"] = start.strftime("%d-%m-%Y")
            params["to_date"] = end.strftime("%d-%m-%Y")
        data = nse.get_json(FILINGS_PATH, params)
        rows = [r for r in as_list(data) if isinstance(r, dict)]
        out.extend(rows)
        total = data.get("totalCount") if isinstance(data, dict) else None
        try:
            if not rows or len(rows) < 20 or (total is not None and len(out) >= int(total)):
                break
        except (TypeError, ValueError):
            break
        page += 1
        time.sleep(PAUSE_SEC)
    return out


def basis_from_text(value):
    text = str(value or "").strip().lower()
    if "non" in text or "stand" in text or text in ("n", "s", "no", "false"):
        return "Standalone"
    if "consol" in text or text in ("c", "y", "yes", "true"):
        return "Consolidated"
    return "Unknown"


def norm_filing(r):
    qe = to_date(r.get("qe_Date"))
    stamps = [to_datetime_safe(r.get(k)) for k in ("revised_Date", "broadcast_Date", "creation_Date") if r.get(k)]
    stamps = [x for x in stamps if pd.notna(x)]
    filed = to_datetime_safe(r.get("broadcast_Date") or r.get("creation_Date") or "")
    return {"qe": qe, "basis": basis_from_text(r.get("consolidated")), "raw_basis": str(r.get("consolidated")),
            "stamp": max(stamps) if stamps else pd.NaT, "filed": filed, "xbrl": r.get("xbrl") or ""}


def choose_filings(filings):
    """Newest quarter L, the quarter before it, and the same quarter a year earlier - one basis for all."""
    good = [f for f in filings if pd.notna(f["qe"]) and f["xbrl"]]
    if not good:
        return []
    newest = max(f["qe"] for f in good)
    bases = {f["basis"] for f in good if f["qe"] == newest}
    basis = "Consolidated" if "Consolidated" in bases else ("Standalone" if "Standalone" in bases else sorted(bases)[0])
    chosen = []
    for low, high in ((0, 0), (80, 100), (350, 380)):
        pool = [f for f in good if low <= (newest - f["qe"]).days <= high]
        same = [f for f in pool if f["basis"] == basis] or pool
        if same:
            chosen.append(max(same, key=lambda f: (f["stamp"] if pd.notna(f["stamp"]) else pd.Timestamp(0))))
    return chosen


def local(tag):
    return str(tag).rsplit("}", 1)[-1].split(":")[-1]


ROUNDING_TO_CRORE = [("lakh", 0.01), ("crore", 1.0), ("million", 0.1), ("thousand", 1e-4), ("actual", 1e-7), ("unit", 1e-7)]


def parse_xbrl(content, qe):
    """XBRL file -> (values in rupees crore, debug info). Looks for the 3-month context ending on qe."""
    root = ET.fromstring(content)
    contexts = {}
    for el in root.iter():
        if local(el.tag) == "context":
            start = end = None
            dims = False
            for sub in el.iter():
                name = local(sub.tag)
                if name == "startDate":
                    start = to_date(sub.text)
                elif name in ("endDate", "instant"):
                    end = to_date(sub.text)
                elif name in ("explicitMember", "typedMember"):
                    dims = True
            contexts[el.get("id")] = (start, end, dims)
    facts, rounding = {}, ""
    for el in root.iter():
        text = (el.text or "").strip()
        if not text:
            continue
        name = local(el.tag)
        if "levelofrounding" in name.lower() and not rounding:
            rounding = text
        ref = el.get("contextRef")
        if ref:
            facts.setdefault(ref, {}).setdefault(name, text)
    candidates = []
    for cid, (start, end, dims) in contexts.items():
        if dims or end is None or pd.isna(end) or end != pd.Timestamp(qe) or start is None or pd.isna(start):
            continue
        days = (end - start).days
        if 70 <= days <= 105:
            candidates.append((abs(days - 91), cid))
    info = {"rounding": rounding, "contexts": len(contexts), "quarter_context": None}
    if not candidates:
        return None, info
    cid = min(candidates)[1]
    info["quarter_context"] = cid
    low = {k.lower(): v for k, v in facts.get(cid, {}).items()}
    info["facts"] = dict(list(facts.get(cid, {}).items())[:70])

    def first(names):
        for n in names:
            if n in low and not np.isnan(to_float(low[n])):
                return to_float(low[n])
        return np.nan

    revenue = first(["revenuefromoperations"])
    other = first(["otherincome"])
    income = first(["income", "totalincome"])
    if np.isnan(income) and not np.isnan(revenue):
        income = revenue + (0 if np.isnan(other) else other)
    profit = first(["profitlossforperiod", "profitloss", "profitlossforperiodfromcontinuingoperations",
                    "profitlossfromcontinuingoperations", "netprofitloss"])
    if np.isnan(profit):
        for k in low:
            if k.startswith("profitloss") and "tax" not in k and "before" not in k and not np.isnan(to_float(low[k])):
                profit = to_float(low[k])
                break
    eps = first(["basicearningslosspersharefromcontinuingand discontinuedoperations".replace(" ", ""),
                 "basicearningslosspersharefromcontinuingoperations"])
    if np.isnan(eps):
        for k in low:
            if "basicearnings" in k and not np.isnan(to_float(low[k])):
                eps = to_float(low[k])
                break
    factor = 0.01
    for word, f in ROUNDING_TO_CRORE:
        if word in rounding.lower():
            factor = f
            break
    out = {"income": income * factor if not np.isnan(income) else np.nan,
           "profit": profit * factor if not np.isnan(profit) else np.nan, "eps": eps}
    info["extracted"] = {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in out.items()}
    if all(np.isnan(v) for v in out.values()):
        return None, info
    return out, info


def best_basis_rows(quarters):
    """Newest-first rows of one basis (Consolidated preferred), one row per quarter end."""
    rows = [q for q in quarters if pd.notna(q["qe"])]
    if not rows:
        return []
    newest = max(q["qe"] for q in rows)
    bases = {q["basis"] for q in rows if q["qe"] == newest}
    basis = "Consolidated" if "Consolidated" in bases else sorted(bases)[0]
    picked = {}
    for q in rows:
        if q["basis"] == basis:
            picked[q["qe"]] = q
    return [picked[k] for k in sorted(picked, reverse=True)]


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
        "Quarter End": latest["qe"].date().isoformat(), "Result Date": latest.get("filed", ""), "Basis": rows[0]["basis"],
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


def process_stock(nse, sym, cached, debug_samples):
    """List the company's filings, read the XBRL files that are new, return its quarter rows."""
    raw = list_filings(nse, symbol=sym)
    filings = [norm_filing(r) for r in raw]
    seen_basis = {f["raw_basis"] for f in filings}
    chosen = choose_filings(filings)
    rows, failures, first_failure = [], 0, ""
    for f in chosen:
        key = (f["qe"].date().isoformat(), f["basis"])
        stamp = f["stamp"].strftime("%Y-%m-%d %H:%M") if pd.notna(f["stamp"]) else ""
        hit = cached.get(key)
        if hit is not None and hit["Filed"] == stamp and stamp:
            rows.append({"qe": f["qe"], "income": to_float(hit["Income (Cr)"]), "profit": to_float(hit["Net Profit (Cr)"]),
                         "eps": to_float(hit["EPS"]), "basis": f["basis"], "stamp": stamp,
                         "filed": (f["filed"].date().isoformat() if pd.notna(f["filed"]) else "")})
            continue
        try:
            content = nse.get_bytes(f["xbrl"])
            values, info = parse_xbrl(content, f["qe"])
            if len(debug_samples) < 4:
                debug_samples.append({"symbol": sym, "url": f["xbrl"], "qe": key[0], "basis": f["basis"], "info": info,
                                      "head": content[:600].decode("utf-8", "replace") if values is None else ""})
            if values is None:
                failures += 1
                first_failure = first_failure or f"{sym} {key[0]}: no 3-month figures found in the XBRL file"
                continue
            rows.append({"qe": f["qe"], "income": values["income"], "profit": values["profit"], "eps": values["eps"],
                         "basis": f["basis"], "stamp": stamp,
                         "filed": (f["filed"].date().isoformat() if pd.notna(f["filed"]) else "")})
        except Exception as error:
            failures += 1
            first_failure = first_failure or f"{sym} {key[0]}: {error}"
        time.sleep(PAUSE_SEC)
    return rows, len(raw), failures, first_failure, seen_basis


def main():
    started = time.time()
    today = today_ist()
    status = {"Note": ""}
    stocks = pd.read_csv("stocks.csv")
    stocks.columns = [c.strip() for c in stocks.columns]
    universe = {str(s).strip().upper() for s in stocks["Symbol"]}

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
    sample = {"meetings": [], "filing_list": None, "xbrl": []}
    try:
        cal, mkeys, n_meetings, msample = fetch_meetings(nse, universe, today)
        status["Meetings read"] = n_meetings
        status["Meeting fields seen"] = " ".join(map(str, mkeys))[:300]
        sample["meetings"] = msample
        status["Results meetings in your list"] = len(cal)
    except Exception as error:
        status["Note"] += f"Results calendar failed: {error}. "
        print("Results calendar failed:", error)
    if len(cal):
        cal["Status"] = cal["Meeting Date"].map(
            lambda d: "Upcoming" if d > today else ("Today" if d == today else "Held"))
        cal.sort_values(["Meeting Date", "Symbol"]).to_csv("results_calendar.csv", index=False)
    elif "Results calendar failed" not in status["Note"] or not os.path.exists("results_calendar.csv"):
        pd.DataFrame(columns=CAL_COLS).to_csv("results_calendar.csv", index=False)   # (a failed fetch keeps the old file)

    # 2. Who to process
    plan = []
    if FETCH_QUARTERLY_FIGURES:
        due = []
        try:
            recent = list_filings(nse, start=today - timedelta(days=RECENT_DAYS), end=today, max_pages=80)
            if recent:
                sample["filing_list"] = recent[:2]
                status["Filing fields seen"] = " ".join(map(str, recent[0].keys()))[:300]
            due = sorted({str(r.get("symbol", "")).strip().upper() for r in recent} & universe,
                         key=lambda x: priority.get(x, 10 ** 6))
        except Exception as error:
            status["Note"] += f"Recent filings list failed: {error}. "
        new, refresh = [], []
        for sym in sorted(universe, key=lambda x: priority.get(x, 10 ** 6)):
            if sym in old.index:
                checked = pd.to_datetime(old.at[sym, "Checked On"], errors="coerce")
                age = (pd.Timestamp(today) - checked).days if pd.notna(checked) else 9999
                limit = NO_DATA_RETRY_DAYS if old.at[sym, "Status"] == "No data" else REFRESH_AFTER_DAYS
                if age > limit:
                    refresh.append((age, sym))
            else:
                new.append(sym)
        refresh = [x for _, x in sorted(refresh, reverse=True)][:BATCH_REFRESH]
        seen = set()
        for sym in due + new[:BATCH_NEW] + refresh:
            if sym not in seen:
                seen.add(sym)
                plan.append(sym)
        print(f"Plan: {len(due)} filed recently, {min(len(new), BATCH_NEW)} new (of {len(new)} waiting), {len(refresh)} refresh")
    else:
        status["Note"] += "Quarterly figures are paused. "

    cached_by_sym = {}
    for rec in old_q.to_dict("records"):
        cached_by_sym.setdefault(rec["Symbol"], {})[(rec["Quarter End"], rec["Basis"])] = rec

    # 3. Process
    new_rows, new_quarters = {}, []
    counts = {"ok": 0, "nodata": 0, "errors": 0, "filings": 0, "failures": 0}
    basis_seen, first_error, first_failure, stopped, attempted, fails_in_row = set(), "", "", "", 0, 0
    for sym in plan:
        if time.time() - started > TIME_LIMIT_SEC:
            stopped = "time limit"
            break
        attempted += 1
        try:
            rows, n_raw, failures, first_fail, seen_b = process_stock(nse, sym, cached_by_sym.get(sym, {}), sample["xbrl"])
            counts["filings"] += n_raw
            counts["failures"] += failures
            basis_seen |= seen_b
            first_failure = first_failure or first_fail
            summary = summarise(sym, rows, today) if rows else None
            if summary is None:
                new_rows[sym] = {"Symbol": sym, "Status": "No data", "Checked On": today.isoformat()}
                counts["nodata"] += 1
            else:
                row, used = summary
                new_rows[sym] = row
                for q in used:
                    new_quarters.append({"Symbol": sym, "Quarter End": q["qe"].date().isoformat(), "Basis": q["basis"],
                                         "Income (Cr)": round(q["income"], 2) if pd.notna(q["income"]) else "",
                                         "Net Profit (Cr)": round(q["profit"], 2) if pd.notna(q["profit"]) else "",
                                         "EPS": round(q["eps"], 2) if pd.notna(q["eps"]) else "",
                                         "Filed": q.get("stamp", "")})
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

    fetched = {q["Symbol"] for q in new_quarters} | set(new_rows)
    kept_q = old_q[~old_q["Symbol"].isin(fetched)]
    all_q = pd.concat([kept_q, pd.DataFrame(new_quarters, columns=QUARTER_COLS)], ignore_index=True)
    all_q = all_q[all_q["Symbol"].isin(universe)]
    all_q.sort_values(["Symbol", "Quarter End"], ascending=[True, False]).to_csv("financials_quarters.csv", index=False)

    try:
        text = json.dumps(sample, indent=1, default=str)
        open("financials_sample.json", "w", encoding="utf-8").write(text[:30000])
    except Exception:
        pass

    status.update({"Host": nse.host or "none worked", "Fetched this run": attempted,
                   "With data": counts["ok"], "No data": counts["nodata"], "Errors": counts["errors"],
                   "Stopped early": stopped, "Filing basis values": " | ".join(sorted(basis_seen))[:120],
                   "Filings read": counts["filings"], "Filing failures": counts["failures"]})
    if first_error:
        status["Note"] += f"First error: {first_error[:200]}. "
    if first_failure:
        status["Note"] += f"First filing problem: {first_failure[:200]}. "
    if nse.last_error and not nse.host:
        status["Note"] += f"Last connection problem: {nse.last_error[:200]}. "
    write_status(status)
    print("Status:", {k: v for k, v in status.items() if "fields" not in k})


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
