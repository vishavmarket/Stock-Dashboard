"""Shareholding pattern (who owns the company) for the stocks in stocks.csv, read from NSE's public website feed.

This is a SEPARATE step that runs after financials.py inside the same workflow. It only writes:
  shareholding.csv         one line per stock: latest quarter, promoters %, public %, change since the quarter before
  fin/sh_A.csv ...         every quarter found for each stock (split by first letter of the symbol)
  shareholding_status.csv  what this run did
  shareholding_sample.json a few raw NSE records and the element names inside one pattern file (for checking)

Companies file their pattern within 21 days after each quarter end (about 21 Jan, 21 Apr, 21 Jul, 21 Oct).
NSE's feed is unofficial for this use. Every failure is caught and written to shareholding_status.csv;
nothing here can stop the financials job or the daily price update.

Phase 1 (this file): promoters, public and employee trusts, from NSE's shareholding list.
FII / DII split: needs the pattern's XBRL file. A few of them are opened each run and their element names are saved to
shareholding_sample.json, so the parser can be written against what NSE really sends instead of guessing.
"""
import json
import os
import re
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from datetime import timedelta

import numpy as np
import pandas as pd

import financials as F

# =====================================================================
# SETTINGS - change only the numbers in this block
# =====================================================================
SH_PATH = "/api/corporate-share-holdings-master"
TIME_LIMIT_SEC = 40 * 60      # stop after this long (what is done is still saved)
PAUSE_SEC = 0.4
STOP_AFTER_FAILS = 15
REFRESH_DAYS = 14             # a stock is looked at again after this many days ...
REFRESH_DAYS_LATE = 3         # ... or this many when a newer quarter should already be out
MAX_QUARTERS_KEPT = 16
PROBE_FILES = 3               # pattern XBRL files opened per run, only to record their element names
FIN_DIR = F.FIN_DIR

SUMMARY_COLS = ["Symbol", "Status", "Checked On", "Quarter End", "Promoters %", "Promoters Chg (pp)",
                "Public %", "Employee Trusts %", "FII %", "FII Chg (pp)", "DII %", "DII Chg (pp)", "Quarters"]
HIST_COLS = ["Symbol", "Quarter End", "Promoters %", "Public %", "Employee Trusts %",
             "FII %", "DII %", "Government %", "Source", "Fetched On"]
STATUS_COLS = ["Run finished (IST)", "Host", "Fetched this run", "With data", "No data", "Errors",
               "Stopped early", "Fields seen", "Note"]


def pct_value(value):
    v = F.to_float(value)
    return round(v, 2) if pd.notna(v) and -0.01 <= v <= 100.01 else np.nan


def parse_records(sym, records, today):
    """NSE shareholding list -> one dict per quarter. Field names are matched loosely, then checked in the sample file."""
    rows = []
    for r in records:
        keys = list(r.keys())
        k_date = F.pick_key(keys, ["date", "asOnDate", "as_on_date", "quarterEnded", "qe_Date"], "date")
        end = F.to_date(r.get(k_date)) if k_date else pd.NaT
        if pd.isna(end):
            continue
        k_pro = F.pick_key(keys, ["pr_and_prgrp", "promoter_and_promoter_group", "promoters"], "pr_and")
        k_pub = F.pick_key(keys, ["public_val", "public", "public_shareholding"], "public")
        k_emp = F.pick_key(keys, ["employeeTrusts", "employee_trusts"], "employee")
        k_src = F.pick_key(keys, ["xbrl", "xbrlFile"], "xbrl")
        pro = pct_value(r.get(k_pro)) if k_pro else np.nan
        pub = pct_value(r.get(k_pub)) if k_pub else np.nan
        if pd.isna(pro) and pd.isna(pub):
            continue
        rows.append({"Symbol": sym, "Quarter End": end.date().isoformat(), "Promoters %": pro, "Public %": pub,
                     "Employee Trusts %": pct_value(r.get(k_emp)) if k_emp else np.nan,
                     "FII %": np.nan, "DII %": np.nan, "Government %": np.nan,
                     "Source": str(r.get(k_src) or "") if k_src else "", "Fetched On": today.isoformat()})
    return rows


def merge_rows(rows):
    """One row per quarter; a later fetch replaces an earlier one but keeps FII / DII figures it does not have."""
    best = {}
    for r in rows:
        key = r["Quarter End"]
        if key in best:
            old = best[key]
            for col in ("FII %", "DII %", "Government %", "Employee Trusts %"):
                if (pd.isna(F.to_float(r.get(col))) or r.get(col) == "") and not pd.isna(F.to_float(old.get(col))):
                    r = dict(r, **{col: old[col]})
        best[key] = r
    return sorted(best.values(), key=lambda x: x["Quarter End"], reverse=True)[:MAX_QUARTERS_KEPT]


def load_hist():
    by = {}
    if os.path.isdir(FIN_DIR):
        for name in sorted(os.listdir(FIN_DIR)):
            if name.startswith("sh_") and name.endswith(".csv"):
                for rec in F.read_csv_safe(os.path.join(FIN_DIR, name), HIST_COLS).to_dict("records"):
                    by.setdefault(rec["Symbol"], []).append(rec)
    return by


def save_hist(by, universe):
    os.makedirs(FIN_DIR, exist_ok=True)
    shards = {}
    for sym, rows in by.items():
        if sym in universe and rows:
            shards.setdefault(F.shard_name(sym), []).extend(rows)
    for name in os.listdir(FIN_DIR):
        if name.startswith("sh_") and name.endswith(".csv") and name[3:-4] not in shards:
            os.remove(os.path.join(FIN_DIR, name))
    for key, rows in shards.items():
        df = pd.DataFrame(rows, columns=HIST_COLS).sort_values(["Symbol", "Quarter End"], ascending=[True, False])
        df.to_csv(os.path.join(FIN_DIR, f"sh_{key}.csv"), index=False)


def summarise(sym, rows, today):
    rows = sorted(rows, key=lambda r: r["Quarter End"], reverse=True)
    if not rows:
        return None
    a = rows[0]
    b = rows[1] if len(rows) > 1 else None

    def chg(col):
        if b is None:
            return ""
        x, y = F.to_float(a.get(col)), F.to_float(b.get(col))
        return round(x - y, 2) if pd.notna(x) and pd.notna(y) else ""

    return {"Symbol": sym, "Status": "OK", "Checked On": today.isoformat(), "Quarter End": a["Quarter End"],
            "Promoters %": a["Promoters %"], "Promoters Chg (pp)": chg("Promoters %"), "Public %": a["Public %"],
            "Employee Trusts %": a["Employee Trusts %"], "FII %": a["FII %"], "FII Chg (pp)": chg("FII %"),
            "DII %": a["DII %"], "DII Chg (pp)": chg("DII %"), "Quarters": len(rows)}


def probe_xbrl(nse, url, store):
    """Record what is inside one pattern XBRL file (element names, dimension members) so the FII / DII parser can be written."""
    try:
        content = nse.get_bytes(url)
        root = ET.fromstring(content)
        names, members, ctx = {}, [], 0
        for el in root.iter():
            n = F.local(el.tag)
            if n == "context":
                ctx += 1
            elif n in ("explicitMember", "typedMember"):
                if len(members) < 60 and (el.text or "").strip() not in members:
                    members.append((el.text or "").strip())
            elif el.get("contextRef"):
                names[n] = names.get(n, 0) + 1
        store.append({"url": url, "bytes": len(content), "contexts": ctx,
                      "elements": dict(sorted(names.items(), key=lambda kv: -kv[1])[:80]),
                      "dimension_members": members,
                      "head": content[:800].decode("utf-8", "replace")})
    except Exception as error:
        store.append({"url": url, "error": str(error)[:200]})


def main():
    started = time.time()
    today = F.today_ist()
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

    old = F.read_csv_safe("shareholding.csv", SUMMARY_COLS).set_index("Symbol")
    hist = load_hist()
    nse = F.Nse()
    sample = {"records": [], "xbrl": []}

    prev_q = F.prev_quarter_end(today)
    plan = []
    for sym in sorted(universe, key=lambda x: priority.get(x, 10 ** 6)):
        if sym not in old.index:
            plan.append((0, sym))
            continue
        checked = pd.to_datetime(old.at[sym, "Checked On"], errors="coerce")
        age = (pd.Timestamp(today) - checked).days if pd.notna(checked) else 9999
        latest = pd.to_datetime(old.at[sym, "Quarter End"], errors="coerce")
        behind = pd.isna(latest) or latest.date() < prev_q
        if age > (REFRESH_DAYS_LATE if behind and (today - prev_q).days > 15 else REFRESH_DAYS):
            plan.append((1, sym))
    plan = [s for _, s in sorted(plan, key=lambda x: (x[0], priority.get(x[1], 10 ** 6)))]
    print(f"Shareholding plan: {len(plan)} stocks")

    new_rows, new_hist = {}, {}
    counts = {"ok": 0, "nodata": 0, "errors": 0}
    stopped, attempted, fails_in_row, first_error, fields, probed = "", 0, 0, "", "", 0
    for sym in plan:
        if time.time() - started > TIME_LIMIT_SEC:
            stopped = "time limit"
            break
        attempted += 1
        try:
            data = nse.get_json(SH_PATH, {"index": "equities", "symbol": sym})
            records = [r for r in F.as_list(data) if isinstance(r, dict)]
            if records and not fields:
                fields = " ".join(map(str, records[0].keys()))[:300]
            if records and len(sample["records"]) < 3:
                sample["records"].append({"symbol": sym, "count": len(records), "first": records[0],
                                          "last": records[-1] if len(records) > 1 else None})
            rows = parse_records(sym, records, today)
            if rows and probed < PROBE_FILES and rows[0]["Source"].startswith("http"):
                probed += 1
                probe_xbrl(nse, sorted(rows, key=lambda r: r["Quarter End"], reverse=True)[0]["Source"], sample["xbrl"])
            merged = merge_rows(rows + hist.get(sym, []))
            summary = summarise(sym, merged, today)
            if summary is None:
                if sym in old.index and old.at[sym, "Status"] == "OK":
                    counts["errors"] += 1
                else:
                    new_rows[sym] = {"Symbol": sym, "Status": "No data", "Checked On": today.isoformat()}
                    counts["nodata"] += 1
            else:
                new_rows[sym] = summary
                new_hist[sym] = merged
                counts["ok"] += 1
            fails_in_row = 0
        except F.NoData:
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

    records_all = {sym: row.to_dict() for sym, row in old.iterrows()}
    for sym, row in new_rows.items():
        base = {c: "" for c in SUMMARY_COLS if c != "Symbol"}
        base.update({k: v for k, v in row.items() if k != "Symbol"})
        records_all[sym] = base
    out = pd.DataFrame.from_dict(records_all, orient="index", columns=[c for c in SUMMARY_COLS if c != "Symbol"])
    out.index.name = "Symbol"
    out = out.reset_index()
    out = out[out["Symbol"].isin(universe)]
    out[SUMMARY_COLS].sort_values("Symbol").to_csv("shareholding.csv", index=False)

    hist.update(new_hist)
    save_hist(hist, universe)
    try:
        if sample["records"] or sample["xbrl"]:
            open("shareholding_sample.json", "w", encoding="utf-8").write(json.dumps(sample, indent=1, default=str)[:30000])
    except Exception:
        pass

    status.update({"Host": nse.host or "none worked", "Fetched this run": attempted, "With data": counts["ok"],
                   "No data": counts["nodata"], "Errors": counts["errors"], "Stopped early": stopped, "Fields seen": fields})
    status["Note"] += f"{int((out['Status'] == 'OK').sum())} of {len(out)} stocks have a shareholding pattern saved. "
    if first_error:
        status["Note"] += f"First error: {first_error[:200]}. "
    if nse.last_error and not nse.host:
        status["Note"] += f"Last connection problem: {nse.last_error[:200]}. "
    row = {c: status.get(c, "") for c in STATUS_COLS}
    row["Run finished (IST)"] = F.ist_now().strftime("%Y-%m-%d %H:%M")
    pd.DataFrame([row], columns=STATUS_COLS).to_csv("shareholding_status.csv", index=False)
    print("Shareholding status:", {k: v for k, v in status.items() if k != "Fields seen"})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        traceback.print_exc()
        try:
            pd.DataFrame([{"Run finished (IST)": F.ist_now().strftime("%Y-%m-%d %H:%M"),
                           "Note": f"Run failed: {error}"[:300]}], columns=STATUS_COLS).to_csv("shareholding_status.csv", index=False)
        except Exception:
            pass
    sys.exit(0)
