"""Quarterly financial results for the stocks in stocks.csv, read from NSE's public website feeds.

This is a SEPARATE job from update.py. It only writes these files:
  financials.csv           one line per stock: latest quarter, sales, net profit, EPS, OPM and growth
  fin/hist_A.csv ...       every quarter and year found for each stock (split by first letter of the symbol)
  results_calendar.csv     board meetings about financial results: recent and upcoming
  financials_status.csv    what this run did (also shown at the top of the Financials tab)
  financials_sample.json   a few raw records from NSE, so field names can be checked

How the figures are found (NSE "integrated filings", 2025 onwards):
  1. one call lists a company's results filings (quarter, consolidated or standalone, link to XBRL file)
  2. the XBRL file of each of the newest quarters (up to FILES_MAX) is read; March filings also carry the full year
  3. growth = this quarter / comparison quarter - 1
Which stocks are processed each run: stocks that filed in the last RECENT_DAYS days first, then stocks
never processed (eligible, most traded first), then a slice of the oldest saved ones.

NSE's feeds are unofficial for this use. They can change, slow down or block cloud servers.
Every failure is caught and written to financials_status.csv; nothing here can stop the daily update.
"""
import workdir  # noqa: F401  (must stay first: makes data/ the working folder)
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
TIME_LIMIT_SEC = 110 * 60    # stop fetching after this long (what is done is still saved)
PAUSE_SEC = 0.4              # pause between requests (NSE is rate limited)
STOP_AFTER_FAILS = 15         # stop early when NSE refuses this many stocks in a row
FETCH_QUARTERLY_FIGURES = True
FILINGS_PATH = "/api/integrated-filing-results"
FILING_TYPE = "Integrated Filing- Financials"
DATA_VER = "4"               # bump this to make every stock be looked at again; saved rows of ROW_VERS are kept and reused
ROW_VERS = {"2", "3", "3x", "4"}        # history rows with these versions mean the same thing, so their files are not downloaded again
YAHOO_FALLBACK = True        # stocks with no filings in NSE's feed get quarterly figures from Yahoo instead (basis shown as "Yahoo")
# "No filings" stocks are tried once more with the SME index and the Yahoo fallback (until their reason says "SME list")
YAHOO_BASIS = "Yahoo"
FIN_DIR = "fin"              # history files, split by first letter of the symbol (fin/hist_A.csv ...)
FILES_MAX = 8                # newest quarter's file and the ones before it, at most this many (NSE's feed starts about Dec 2024)

# "Income (Cr)" in the summary means SALES (revenue from operations) since DATA_VER 2; "Net Profit (Cr)" means
# profit attributable to the owners of the company. Screener uses the same two definitions.
SUMMARY_COLS = ["Symbol", "Status", "Checked On", "Quarter End", "Result Date", "Basis",
                "Income (Cr)", "Income YoY %", "Income QoQ %",
                "Net Profit (Cr)", "Profit YoY %", "Profit QoQ %", "Profit Note",
                "EPS", "EPS YoY %", "Quarters",
                "EPS QoQ %", "OPM %", "Data Ver", "No Data Reason", "Profit YoY Note", "Profit QoQ Note"]
HIST_COLS = ["Symbol", "Basis", "Type", "Period End", "Sales (Cr)", "Expenses (Cr)", "Operating Profit (Cr)",
             "Other Income (Cr)", "Interest (Cr)", "Depreciation (Cr)", "PBT (Cr)", "Tax (Cr)",
             "Net Profit (Cr)", "EPS", "Source QE", "Filed", "Result Date", "Ver", "Format"]
NUM_HIST = ["Sales (Cr)", "Expenses (Cr)", "Operating Profit (Cr)", "Other Income (Cr)", "Interest (Cr)",
            "Depreciation (Cr)", "PBT (Cr)", "Tax (Cr)", "Net Profit (Cr)", "EPS"]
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
def list_filings(nse, symbol=None, start=None, end=None, max_pages=12, index_name="equities"):
    out, page = [], 1
    while page <= max_pages:
        params = {"index": index_name, "type": FILING_TYPE, "page": page, "size": 20, "period_ended": "all"}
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


def stamp_of(f):
    return f["stamp"] if pd.notna(f["stamp"]) else pd.Timestamp(0)


def choose_files(filings):
    """Which results files to download for one company: the newest FILES_MAX quarters, one file each.

    A real NSE results file holds only its own period (a quarter, or the full year in a March filing), so every
    quarter needs its own file. One basis (consolidated preferred) is used for all files."""
    good = [f for f in filings if pd.notna(f["qe"]) and f["xbrl"]]
    if not good:
        return [], ""
    newest = max(f["qe"] for f in good)
    bases = {f["basis"] for f in good if f["qe"] == newest}
    basis = "Consolidated" if "Consolidated" in bases else ("Standalone" if "Standalone" in bases else sorted(bases)[0])
    by_q = {}
    for f in good:
        if f["basis"] != basis:
            continue
        cur = by_q.get(f["qe"])
        if cur is None or stamp_of(f) > stamp_of(cur):      # a revised filing replaces the original
            by_q[f["qe"]] = f
    qes = sorted(by_q, reverse=True)[:FILES_MAX]
    return [by_q[q] for q in qes], basis


def local(tag):
    return str(tag).rsplit("}", 1)[-1].split(":")[-1]


# XBRL element names (lower case) for each figure we keep. First name found wins.
TAGS = {
    # insurers have no "revenue from operations": premium stands in (general: Ind AS, then old format; life: net premium)
    "sales": ["revenuefromoperations", "insurancerevenue", "premiumearned", "netpremiumincome"],
    "other": ["otherincome"],
    "income": ["income", "totalincome"],
    "expenses": ["expenses", "totalexpenses"],
    "finance": ["financecosts"],
    "dep": ["depreciationdepletionandamortisationexpense"],
    "pbt": ["profitbeforetax", "profitlossbeforetax", "profitorlossbeforetax"],
    "tax": ["taxexpense", "provisionsfortaxes", "provisionfortax"],
    "np_total": ["profitlossforperiod", "profitloss", "profitlossforperiodfromcontinuingoperations",
                 "profitlossfromcontinuingoperations", "netprofitloss",
                 "profitlossaftertaxandextraordinaryitems", "profitlossaftertax"],
    "np_owner": ["profitorlossattributabletoownersofparent", "profitlossattributabletoownersofparent"],
}
EPS_TAGS = ["basicearningslosspersharefromcontinuinganddiscontinuedoperations",
            "basicearningslosspersharefromcontinuingoperations",
            "basicanddilutedepsafterextraordinaryitemsnetoftaxexpensefortheperiodnottobeannualized"]
CRORE = 1e-7      # NSE's XBRL files hold full rupees whatever 'level of rounding' says (checked on real files)


def period_values(low):
    """One period's facts (dict of lower-case element name -> text) -> figures in rupees crore."""
    def first(names):
        for n in names:
            if n in low and not np.isnan(to_float(low[n])):
                return to_float(low[n])
        return np.nan

    v = {k: first(names) for k, names in TAGS.items()}
    # "carried" = profit carried to balance sheet: the running total of all years, never a quarter's profit
    skip = ("discontinu", "discontin", "noncontrolling", "comprehensive", "beforetax", "before", "carried")
    if np.isnan(v["np_owner"]):                      # fallback: any 'profit ... attributable to owners of parent' element
        for k in low:
            if "attributabletoownersofparent" in k and "profit" in k and not any(x in k for x in skip) \
                    and not np.isnan(to_float(low[k])):
                v["np_owner"] = to_float(low[k])
                break
    if np.isnan(v["np_total"]):
        for k in low:
            if k.startswith("profitloss") and "tax" not in k and not any(x in k for x in skip) \
                    and not np.isnan(to_float(low[k])):
                v["np_total"] = to_float(low[k])
                break
    eps = first(EPS_TAGS)
    if np.isnan(eps):
        for k in low:
            if "basicearnings" in k and not np.isnan(to_float(low[k])):
                eps = to_float(low[k])
                break
    total_income = v["income"]
    if np.isnan(total_income) and not np.isnan(v["sales"]):
        total_income = v["sales"] + (0 if np.isnan(v["other"]) else v["other"])
    sales = v["sales"]
    if np.isnan(sales) and not np.isnan(total_income):      # banks and other formats: total income stands in for sales
        sales = total_income
    net = v["np_owner"] if not np.isnan(v["np_owner"]) else v["np_total"]
    fixed = ""
    # Safety net (DATA_VER 4): an exact 0 for profit while EPS, total profit or PBT - tax say otherwise is a wrong
    # element (usually a 'discontinued operations' line that is zero), not a real zero.
    if not np.isnan(net) and net == 0:
        if not np.isnan(v["np_total"]) and v["np_total"] != 0:
            net, fixed = v["np_total"], "total profit used (owners' line was 0)"
        elif not np.isnan(v["pbt"]) and not np.isnan(v["tax"]) and v["pbt"] - v["tax"] != 0:
            net, fixed = v["pbt"] - v["tax"], "PBT minus tax used (profit lines were 0)"
    elif np.isnan(net) and not np.isnan(v["pbt"]) and not np.isnan(v["tax"]):
        net, fixed = v["pbt"] - v["tax"], "PBT minus tax used (no profit line found)"
    # Screener-style operating figures: expenses without interest and depreciation, operating profit = sales - expenses
    op_exp = op_profit = np.nan
    if not np.isnan(v["expenses"]) and not np.isnan(v["sales"]):
        op_exp = v["expenses"] - (0 if np.isnan(v["finance"]) else v["finance"]) - (0 if np.isnan(v["dep"]) else v["dep"])
        op_profit = v["sales"] - op_exp
    out = {"sales": sales, "expenses": op_exp, "op": op_profit, "other": v["other"], "interest": v["finance"],
           "dep": v["dep"], "pbt": v["pbt"], "tax": v["tax"], "net": net}
    out = {k: (x * CRORE if not np.isnan(x) else np.nan) for k, x in out.items()}
    out["eps"] = eps
    out["_fix"] = fixed
    out["_fmt"] = "IndAS" if "insurancerevenue" in low else ("Insurer" if ("premiumearned" in low or "netpremiumincome" in low) else "")
    return out


def parse_xbrl(content):
    """XBRL file -> (list of periods, debug info).

    A period is a 3-month ('Q') or 12-month ('Y') stretch with no extra dimensions; its figures are in rupees crore.
    A real file usually holds just one (its own quarter, or the full year in a March filing); extra periods are kept if present."""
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
    periods, seen = [], {}
    for cid, (start, end, dims) in contexts.items():
        if dims or end is None or pd.isna(end) or start is None or pd.isna(start):
            continue
        days = (end - start).days
        kind = "Q" if 70 <= days <= 105 else ("Y" if 350 <= days <= 380 else "")
        if not kind:
            continue
        low = {k.lower(): v for k, v in facts.get(cid, {}).items()}
        if not low:
            continue
        vals = period_values(low)
        filled = sum(1 for k, x in vals.items() if not k.startswith("_") and not pd.isna(x))
        if filled == 0:
            continue
        key = (kind, end)
        if key in seen and seen[key][0] >= filled:      # same period twice: keep the one with more figures
            continue
        seen[key] = (filled, {"type": kind, "end": end, "v": vals, "tags": sorted(facts.get(cid, {}).keys())[:60]})
    periods = [p for _, p in seen.values()]
    periods.sort(key=lambda p: (p["type"], p["end"]), reverse=True)
    prof = {}
    if periods:                                         # profit-like elements of the newest period (for diagnosing)
        for k, x in sorted(facts.get(next((c for c, (st, en, dm) in contexts.items()
                                           if not dm and en == periods[0]["end"]), None), {}).items()):
            if "profit" in k.lower() or "earning" in k.lower():
                prof[k] = x
    info = {"rounding": rounding, "contexts": len(contexts),
            "fixes": sorted({p["v"].get("_fix", "") for p in periods if p["v"].get("_fix")}),
            "profit_elements": dict(list(prof.items())[:30]),
            "periods": [f'{p["type"]} {p["end"].date()}' for p in periods],
            "tags": periods[0]["tags"] if periods else []}
    return periods, info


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


def r2(x):
    return round(float(x), 2) if pd.notna(x) else ""


def quarter_rows(hist):
    """History rows (all periods, both bases) -> quarter rows the summary is worked out from."""
    out = []
    for h in hist:
        if h["Type"] != "Q":
            continue
        end = to_date(h["Period End"])
        if pd.isna(end):
            continue
        sales, op = to_float(h["Sales (Cr)"]), to_float(h["Operating Profit (Cr)"])
        out.append({"qe": end, "basis": h["Basis"], "income": sales, "profit": to_float(h["Net Profit (Cr)"]),
                    "eps": to_float(h["EPS"]), "filed": h.get("Result Date", ""), "fmt": h.get("Format", ""),
                    "opm": (op / sales * 100) if pd.notna(op) and pd.notna(sales) and sales > 0 else np.nan})
    return out


def profit_note(latest_profit, base):
    """Label for a profit growth that cannot be shown as a percentage."""
    if base is None:
        return "No earlier quarter"
    p0 = base["profit"]
    if pd.isna(latest_profit) or pd.isna(p0):
        return "No figure"
    if p0 <= 0 < latest_profit:
        return "Turnaround"
    if latest_profit <= 0 < p0:
        return "Fell to loss"
    if latest_profit <= 0 and p0 <= 0:
        return "Loss"
    return ""


def summarise(sym, quarters, checked_on):
    rows = best_basis_rows(quarters)
    if not rows:
        return None
    latest = rows[0]
    yoy = partner(rows, latest, 350, 380)
    qoq = partner(rows, latest, 80, 100)
    # an insurer that moved to the new accounting format: the two quarters are not like for like, so no growth figures
    changed_y = yoy is not None and yoy.get("fmt", "") != latest.get("fmt", "")
    changed_q = qoq is not None and qoq.get("fmt", "") != latest.get("fmt", "")
    if changed_y:
        yoy = None
    if changed_q:
        qoq = None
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
        "Profit YoY Note": "Accounting changed" if changed_y else profit_note(latest["profit"], yoy),
        "Profit QoQ Note": "Accounting changed" if changed_q else profit_note(latest["profit"], qoq),
        "EPS": round(latest["eps"], 2) if pd.notna(latest["eps"]) else np.nan,
        "EPS YoY %": growth(latest["eps"], yoy["eps"]) if yoy else np.nan,
        "Quarters": len(rows),
        "EPS QoQ %": growth(latest["eps"], qoq["eps"]) if qoq else np.nan,
        "OPM %": round(latest["opm"], 1) if pd.notna(latest["opm"]) else np.nan,
        "Data Ver": DATA_VER}


# ---------------------------------------------------------------------
# History files: every period of every stock, split by first letter so the page can load one small file
# ---------------------------------------------------------------------
def shard_name(sym):
    ch = str(sym)[:1].upper()
    return ch if ch.isalpha() else "0"


def read_csv_safe(path, columns):
    try:
        df = pd.read_csv(path, dtype=str).fillna("")
        for col in columns:
            if col not in df.columns:
                df[col] = ""
        return df[columns]
    except Exception:
        return pd.DataFrame(columns=columns)


def load_hist():
    by = {}
    if os.path.isdir(FIN_DIR):
        for name in sorted(os.listdir(FIN_DIR)):
            if name.startswith("hist_") and name.endswith(".csv"):
                for rec in read_csv_safe(os.path.join(FIN_DIR, name), HIST_COLS).to_dict("records"):
                    by.setdefault(rec["Symbol"], []).append(rec)
    return by


def merge_hist(rows):
    """One row per (basis, type, period end): the most recently filed wins, the file of the period itself on a tie.
    Keeps the newest 16 quarters and 6 years per basis."""
    best = {}
    for r in rows:
        key = (r["Basis"], r["Type"], r["Period End"])
        rank = (str(r["Filed"]), 1 if r["Source QE"] == r["Period End"] else 0)
        if key not in best or rank > best[key][0]:
            best[key] = (rank, r)
    grouped = {}
    for (basis, typ, end), (_, r) in best.items():
        grouped.setdefault((basis, typ), []).append(r)
    out = []
    for (basis, typ), items in grouped.items():
        items.sort(key=lambda r: r["Period End"], reverse=True)
        out.extend(items[:16 if typ == "Q" else 6])
    return out


def save_hist(by, universe):
    os.makedirs(FIN_DIR, exist_ok=True)
    shards = {}
    for sym, rows in by.items():
        if sym in universe and rows:
            shards.setdefault(shard_name(sym), []).extend(rows)
    for name in os.listdir(FIN_DIR):
        if name.startswith("hist_") and name.endswith(".csv") and name[5:-4] not in shards:
            os.remove(os.path.join(FIN_DIR, name))
    for key, rows in shards.items():
        df = pd.DataFrame(rows, columns=HIST_COLS)
        df = df.sort_values(["Symbol", "Basis", "Type", "Period End"], ascending=[True, True, True, False])
        df.to_csv(os.path.join(FIN_DIR, f"hist_{key}.csv"), index=False)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def write_status(values):
    row = {c: values.get(c, "") for c in STATUS_COLS}
    row["Run finished (IST)"] = ist_now().strftime("%Y-%m-%d %H:%M")
    pd.DataFrame([row], columns=STATUS_COLS).to_csv("financials_status.csv", index=False)


def hist_row(sym, basis, p, src_qe, stamp, filed_date):
    v = p["v"]
    return {"Symbol": sym, "Basis": basis, "Type": p["type"], "Period End": p["end"].date().isoformat(),
            "Sales (Cr)": r2(v["sales"]), "Expenses (Cr)": r2(v["expenses"]), "Operating Profit (Cr)": r2(v["op"]),
            "Other Income (Cr)": r2(v["other"]), "Interest (Cr)": r2(v["interest"]),
            "Depreciation (Cr)": r2(v["dep"]), "PBT (Cr)": r2(v["pbt"]), "Tax (Cr)": r2(v["tax"]),
            "Net Profit (Cr)": r2(v["net"]), "EPS": r2(v["eps"]),
            "Source QE": src_qe, "Filed": stamp, "Result Date": filed_date, "Ver": DATA_VER,
            "Format": v.get("_fmt") or ("Insurer" if sym in INSURERS else "")}


def to_num(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def suspicious(r):
    """A saved quarter read before the DATA_VER 4 fix whose profit is an exact 0 (or was patched in the meantime)."""
    return r.get("Ver") in ("2", "3", "3x") and (to_num(r.get("Net Profit (Cr)")) == 0 or r.get("Ver") == "3x")


def repair_zero_profit(r):
    """Interim repair of a saved row (until its file is read again): a 0 profit becomes PBT minus tax when those exist.
    Patched rows get Ver '3x' so the next read of the stock still downloads their files again."""
    if r.get("Ver") in ("2", "3") and to_num(r.get("Net Profit (Cr)")) == 0:
        pbt, tax = to_num(r.get("PBT (Cr)")), to_num(r.get("Tax (Cr)"))
        if pbt is not None and tax is not None and round(pbt - tax, 2) != 0:
            r = dict(r)
            r["Net Profit (Cr)"] = round(pbt - tax, 2)
            r["Ver"] = "3x"
    return r


# Yahoo statement line names (first one found wins). Values are full rupees; EPS is per share.
YAHOO_LINES = {
    "sales": ["Total Revenue", "Operating Revenue"],
    "net": ["Net Income Common Stockholders", "Net Income", "Net Income From Continuing Operation Net Minority Interest"],
    "eps": ["Basic EPS", "Diluted EPS"],
    "op": ["Operating Income", "EBIT"],
    "pbt": ["Pretax Income"],
    "tax": ["Tax Provision"],
    "interest": ["Interest Expense"],
    "dep": ["Reconciled Depreciation", "Depreciation And Amortization In Income Statement"],
    "other": ["Other Income Expense", "Other Non Operating Income Expenses"],
    "expenses": ["Total Expenses"],
}


def yahoo_quarter_rows(sym, debug_samples=None):
    """Quarterly figures from Yahoo (unofficial) as history rows, or [] when Yahoo has none. Never raises."""
    try:
        import yfinance as yf
        frame = yf.Ticker(sym + ".NS").quarterly_income_stmt
    except Exception as error:
        if debug_samples is not None and len(debug_samples) < 12:
            debug_samples.append({"symbol": sym, "yahoo_error": str(error)[:200]})
        return []
    if frame is None or getattr(frame, "empty", True):
        return []
    rows = []
    for col in frame.columns:
        end = pd.Timestamp(col)
        if pd.isna(end):
            continue
        end = end.tz_localize(None) if end.tzinfo is not None else end

        def get(key, scale=1.0):
            for name in YAHOO_LINES[key]:
                if name in frame.index:
                    v = to_float(frame.at[name, col])
                    if pd.notna(v):
                        return v * scale
            return np.nan
        sales, net = get("sales", CRORE), get("net", CRORE)
        if pd.isna(sales) and pd.isna(net):
            continue
        rows.append({"Symbol": sym, "Basis": YAHOO_BASIS, "Type": "Q", "Period End": end.date().isoformat(),
                     "Sales (Cr)": r2(sales), "Expenses (Cr)": r2(get("expenses", CRORE)), "Operating Profit (Cr)": r2(get("op", CRORE)),
                     "Other Income (Cr)": r2(get("other", CRORE)), "Interest (Cr)": r2(get("interest", CRORE)),
                     "Depreciation (Cr)": r2(get("dep", CRORE)), "PBT (Cr)": r2(get("pbt", CRORE)), "Tax (Cr)": r2(get("tax", CRORE)),
                     "Net Profit (Cr)": r2(net), "EPS": r2(get("eps")),
                     "Source QE": end.date().isoformat(), "Filed": "Yahoo", "Result Date": "", "Ver": DATA_VER})
    if rows and debug_samples is not None and len(debug_samples) < 12:
        debug_samples.append({"symbol": sym, "yahoo_rows": len(rows), "newest": rows[0]["Period End"]})
    return rows


SME_USED = []     # symbols whose filings were found under NSE's SME index (shown in the status note)


def process_stock(nse, sym, cached, debug_samples):
    """List the company's filings, read the XBRL files not read before, return all its history rows."""
    raw = list_filings(nse, symbol=sym)
    if not raw:
        try:                                          # companies that listed on the SME platform file under another index
            raw = list_filings(nse, symbol=sym, index_name="sme", max_pages=3)
        except Exception:
            raw = []
        if raw:
            SME_USED.append(sym)
    if not raw and YAHOO_FALLBACK:
        ycached = [r for r in cached if r.get("Basis") == YAHOO_BASIS]
        yrows = yahoo_quarter_rows(sym, debug_samples)
        time.sleep(PAUSE_SEC)
        if yrows:
            return merge_hist(yrows), 0, 0, "", set(), ""
        if ycached:                                   # Yahoo failed this time: keep what was saved before
            return merge_hist(ycached), 0, 0, "", set(), ""
    filings = [norm_filing(r) for r in raw]
    seen_basis = {f["raw_basis"] for f in filings}
    chosen, _ = choose_files(filings)
    cached = [r for r in cached if r["Ver"] in ROW_VERS]
    if sym in INSURERS:                                # rows read before insurers were understood hold wrong figures
        cached = [r for r in cached if r.get("Format")]
    bad = {(r["Source QE"], r["Basis"], r["Filed"]) for r in cached if suspicious(r)}
    dropped = [r for r in cached if (r["Source QE"], r["Basis"], r["Filed"]) in bad]
    cached = [r for r in cached if (r["Source QE"], r["Basis"], r["Filed"]) not in bad]   # read those files again
    done = {(r["Source QE"], r["Basis"], r["Filed"]) for r in cached}
    rows, failures, first_failure, year_only, unreadable = list(cached), 0, "", 0, 0
    for f in chosen:
        qe_iso = f["qe"].date().isoformat()
        stamp = f["stamp"].strftime("%Y-%m-%d %H:%M") if pd.notna(f["stamp"]) else ""
        if stamp and (qe_iso, f["basis"], stamp) in done:
            continue                                  # this exact filing was read before
        try:
            content = nse.get_bytes(f["xbrl"])
            periods, info = parse_xbrl(content)
            if len(debug_samples) < 4 or (info.get("fixes") and len(debug_samples) < 10):
                debug_samples.append({"symbol": sym, "url": f["xbrl"], "qe": qe_iso, "basis": f["basis"], "info": info,
                                      "head": content[:600].decode("utf-8", "replace") if not periods else ""})
            if not any(p["type"] == "Q" for p in periods):
                failures += 1
                year_only += 1 if periods else 0
                first_failure = first_failure or f"{sym} {qe_iso}: no 3-month figures found in the XBRL file"
                continue
            filed_date = f["filed"].date().isoformat() if pd.notna(f["filed"]) else ""
            for p in periods:
                rows.append(hist_row(sym, f["basis"], p, qe_iso, stamp, filed_date))
        except Exception as error:
            failures += 1
            unreadable += 1
            first_failure = first_failure or f"{sym} {qe_iso}: {error}"
        time.sleep(PAUSE_SEC)
    read_again = {(r["Source QE"], r["Basis"], r["Filed"]) for r in rows if r["Ver"] == DATA_VER}
    rows.extend(repair_zero_profit(r) for r in dropped if (r["Source QE"], r["Basis"], r["Filed"]) not in read_again)
    if not raw:
        reason = "No results filings in NSE's feed (new listing, or not covered); SME list and Yahoo had none either" if YAHOO_FALLBACK \
            else "No results filings in NSE's feed (new listing, or not covered)"
    elif not chosen:
        reason = "Filings listed, but none with a figures file"
    elif year_only and not unreadable:
        reason = "Only half-yearly or annual figures filed"
    elif unreadable:
        reason = "Results file could not be read (will be retried)"
    else:
        reason = "No quarterly figures in the files"
    return merge_hist(rows), len(raw), failures, first_failure, seen_basis, reason


INSURERS = set()      # filled in main() from stocks.csv


def main():
    started = time.time()
    today = today_ist()
    status = {"Note": ""}
    stocks = pd.read_csv("stocks.csv")
    stocks.columns = [c.strip() for c in stocks.columns]
    universe = {str(s).strip().upper() for s in stocks["Symbol"]}

    INSURERS.update(str(r["Symbol"]).strip().upper() for _, r in stocks.iterrows()
                    if str(r.get("Basic Industry", "")).strip() in ("General Insurance", "Life Insurance"))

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
    hist = load_hist()
    for sym in hist:
        hist[sym] = [repair_zero_profit(r) for r in hist[sym]]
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
        new, refresh, upgrade = [], [], []
        for sym in sorted(universe, key=lambda x: priority.get(x, 10 ** 6)):
            if sym in old.index:
                if sym in INSURERS and any(not r.get("Format") for r in hist.get(sym, [])):
                    upgrade.append(sym)
                    continue
                if (YAHOO_FALLBACK and old.at[sym, "Status"] == "No data" and str(old.at[sym, "No Data Reason"]).startswith("No results filings")
                        and "SME list" not in str(old.at[sym, "No Data Reason"])):
                    upgrade.append(sym)                # try once more with the Yahoo fallback
                    continue
                if old.at[sym, "Data Ver"] != DATA_VER:
                    upgrade.append(sym)                # saved with older definitions: read again (most traded first)
                    continue
                checked = pd.to_datetime(old.at[sym, "Checked On"], errors="coerce")
                age = (pd.Timestamp(today) - checked).days if pd.notna(checked) else 9999
                limit = NO_DATA_RETRY_DAYS if old.at[sym, "Status"] == "No data" else REFRESH_AFTER_DAYS
                if age > limit:
                    refresh.append((age, sym))
            else:
                new.append(sym)
        waiting = sorted(new + upgrade, key=lambda x: priority.get(x, 10 ** 6))
        refresh = [x for _, x in sorted(refresh, reverse=True)][:BATCH_REFRESH]
        seen = set()
        for sym in due + waiting[:BATCH_NEW] + refresh:
            if sym not in seen:
                seen.add(sym)
                plan.append(sym)
        print(f"Plan: {len(due)} filed recently, {min(len(waiting), BATCH_NEW)} new or upgrade (of {len(waiting)} waiting), {len(refresh)} refresh")
        status["Note"] += f"{len(waiting)} stocks still waiting for the current data version. "
    else:
        status["Note"] += "Quarterly figures are paused. "

    # 3. Process
    new_rows, new_hist = {}, {}
    counts = {"ok": 0, "nodata": 0, "errors": 0, "filings": 0, "failures": 0}
    basis_seen, first_error, first_failure, stopped, attempted, fails_in_row = set(), "", "", "", 0, 0
    for sym in plan:
        if time.time() - started > TIME_LIMIT_SEC:
            stopped = "time limit"
            break
        attempted += 1
        try:
            rows, n_raw, failures, first_fail, seen_b, reason = process_stock(nse, sym, hist.get(sym, []), sample["xbrl"])
            counts["filings"] += n_raw
            counts["failures"] += failures
            basis_seen |= seen_b
            first_failure = first_failure or first_fail
            summary = summarise(sym, quarter_rows(rows), today) if rows else None
            if summary is None:
                if failures and sym in old.index and old.at[sym, "Status"] == "OK":
                    counts["errors"] += 1             # downloads failed: keep what is already saved, try again next run
                else:
                    new_rows[sym] = {"Symbol": sym, "Status": "No data", "Checked On": today.isoformat(), "Data Ver": DATA_VER,
                                     "No Data Reason": reason}
                    counts["nodata"] += 1
            else:
                new_rows[sym] = summary
                new_hist[sym] = rows
                counts["ok"] += 1
            fails_in_row = 0
        except NoData:
            new_rows[sym] = {"Symbol": sym, "Status": "No data", "Checked On": today.isoformat(), "Data Ver": DATA_VER,
                             "No Data Reason": "No results filings in NSE's feed (new listing, or not covered)"}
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
    # Stocks not read again yet: work their summary out again from the repaired history (no download) and keep their
    # old data version, so they are still read properly later.
    for sym, rows in hist.items():
        if sym in new_rows or sym not in universe or sym not in old.index or old.at[sym, "Status"] != "OK":
            continue
        if not any(r.get("Ver") == "3x" for r in rows):
            continue
        summary = summarise(sym, quarter_rows(rows), today)
        if summary:
            for k in SUMMARY_COLS:
                if k in summary and k not in ("Symbol", "Checked On", "Data Ver", "Status"):
                    v = summary[k]
                    records[sym][k] = "" if (isinstance(v, float) and np.isnan(v)) else str(v)
    # The two profit labels (YoY and QoQ) are worked out again for every saved stock from its history (no download)
    for sym, rows in hist.items():
        if sym in new_rows or sym not in records or records[sym].get("Status") != "OK":
            continue
        summary = summarise(sym, quarter_rows(rows), today)
        if summary:
            records[sym]["Profit YoY Note"] = summary["Profit YoY Note"]
            records[sym]["Profit QoQ Note"] = summary["Profit QoQ Note"]
    for sym, row in new_rows.items():
        base = {c: "" for c in SUMMARY_COLS if c != "Symbol"}
        base.update({k: v for k, v in row.items() if k != "Symbol"})
        records[sym] = base
    merged = pd.DataFrame.from_dict(records, orient="index", columns=[c for c in SUMMARY_COLS if c != "Symbol"])
    merged.index.name = "Symbol"
    merged = merged.reset_index()
    merged = merged[merged["Symbol"].isin(universe)]
    merged[SUMMARY_COLS].sort_values("Symbol").to_csv("financials.csv", index=False)
    current = int((merged["Data Ver"] == DATA_VER).sum())

    hist.update(new_hist)
    save_hist(hist, universe)

    try:
        text = json.dumps(sample, indent=1, default=str)
        open("financials_sample.json", "w", encoding="utf-8").write(text[:30000])
    except Exception:
        pass

    if SME_USED:
        status["Note"] += f"{len(SME_USED)} stocks had their filings under NSE's SME index (e.g. {', '.join(SME_USED[:5])}). "
    status.update({"Host": nse.host or "none worked", "Fetched this run": attempted,
                   "With data": counts["ok"], "No data": counts["nodata"], "Errors": counts["errors"],
                   "Stopped early": stopped, "Filing basis values": " | ".join(sorted(basis_seen))[:120],
                   "Filings read": counts["filings"], "Filing failures": counts["failures"]})
    status["Note"] += f"{current} of {len(merged)} saved stocks are on data version {DATA_VER}. "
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
