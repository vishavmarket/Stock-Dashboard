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
FII / DII split: read from each pattern's XBRL file (rows "Institutions - Foreign" and "Institutions - Domestic"),
for the newest INST_QUARTERS quarters. The unit is checked against the public % from the list before a figure is used.
"""
import workdir  # noqa: F401  (must stay first: makes data/ the working folder)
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
TIME_LIMIT_SEC = 50 * 60      # stop after this long (what is done is still saved)
INST_QUARTERS = 5             # FII / DII figures are read from the pattern files of this many newest quarters
LIST_PHASE_SEC = 20 * 60      # the quarterly list is read first, for at most this long; the rest of the time fills FII / DII
PAUSE_SEC = 0.4
STOP_AFTER_FAILS = 15
REFRESH_DAYS = 14             # a stock is looked at again after this many days ...
REFRESH_DAYS_LATE = 3         # ... or this many when a newer quarter should already be out
MAX_QUARTERS_KEPT = 16
FIN_DIR = F.FIN_DIR

SUMMARY_COLS = ["Symbol", "Status", "Checked On", "Quarter End", "Promoters %", "Promoters Chg (pp)",
                "Public %", "Employee Trusts %", "FII %", "FII Chg (pp)", "DII %", "DII Chg (pp)", "Quarters"]
HIST_COLS = ["Symbol", "Quarter End", "Promoters %", "Public %", "Employee Trusts %",
             "FII %", "DII %", "Government %", "Source", "Fetched On", "Inst Tried"]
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
                     "Source": str(r.get(k_src) or "") if k_src else "", "Fetched On": today.isoformat(), "Inst Tried": ""})
    quarter_ends = [r for r in rows if r["Quarter End"][5:] in ("03-31", "06-30", "09-30", "12-31")]
    return quarter_ends or rows      # NSE also lists patterns filed for other dates (events); keep quarter ends when there are any


def merge_rows(rows):
    """One row per quarter; a later fetch replaces an earlier one but keeps FII / DII figures it does not have."""
    best = {}
    for r in rows:
        key = r["Quarter End"]
        if key in best:
            old = best[key]
            for col in ("FII %", "DII %", "Government %", "Employee Trusts %", "Inst Tried"):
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


def parse_institutions(content, public_pct):
    """Pattern XBRL file -> (fii %, dii %, government %, info). Percentages of all shares.

    The file has one value per category (a context with one dimension member, e.g. InstitutionsForeignMember).
    Its unit (percent or fraction) is worked out by comparing its public figure with the list's public %."""
    root = ET.fromstring(content)
    member_of = {}
    for el in root.iter():
        if F.local(el.tag) == "context":
            members = [(m.text or "").strip().split(":")[-1] for m in el.iter() if F.local(m.tag) == "explicitMember"]
            if len(members) == 1:
                member_of[el.get("id")] = members[0]
    values = {}
    for tag in ("ShareholdingAsAPercentageOfTotalNumberOfShares", "PercentageOfTotalVotingRights"):
        for el in root.iter():
            if F.local(el.tag) == tag and el.get("contextRef") in member_of:
                v = F.to_float(el.text)
                if pd.notna(v):
                    values.setdefault(member_of[el.get("contextRef")], {}).setdefault(tag, v)
    pick = lambda name: next((values[name][t] for t in ("ShareholdingAsAPercentageOfTotalNumberOfShares", "PercentageOfTotalVotingRights")
                              if name in values and t in values[name]), np.nan)
    pub_file, pub_list = pick("PublicShareholdingMember"), F.to_float(public_pct)
    scale = np.nan
    if pd.notna(pub_file) and pub_file > 0 and pd.notna(pub_list) and pub_list > 0:
        ratio = pub_list / pub_file
        scale = 1.0 if 0.95 < ratio < 1.05 else (100.0 if 95 < ratio < 105 else np.nan)
    info = {"members": sorted(values)[:40], "public_file": None if pd.isna(pub_file) else pub_file, "public_list": None if pd.isna(pub_list) else pub_list,
            "scale": None if pd.isna(scale) else scale}
    if pd.isna(scale):
        return np.nan, np.nan, np.nan, info
    cut = lambda v: round(v * scale, 2) if pd.notna(v) and 0 <= v * scale <= 100.01 else np.nan
    return cut(pick("InstitutionsForeignMember")), cut(pick("InstitutionsDomesticMember")), cut(pick("GovernmentsMember")), info


def fill_institutions(nse, hist, plan_syms, deadline, store):
    """Read FII / DII for the newest quarters that do not have them yet. Returns how many files were read."""
    done = 0
    for sym in plan_syms:
        rows = sorted(hist.get(sym, []), key=lambda r: r["Quarter End"], reverse=True)[:INST_QUARTERS]
        for r in rows:
            if time.time() > deadline:
                return done
            src = str(r.get("Source") or "")
            if r.get("Inst Tried") or not src.startswith("http") or not src.endswith(".xml"):
                continue
            try:
                fii, dii, gov, info = parse_institutions(nse.get_bytes(src), r.get("Public %"))
                r["Inst Tried"] = "1"
                if pd.notna(fii) or pd.notna(dii):
                    r["FII %"], r["DII %"] = fii, dii
                    r["Government %"] = gov
                elif len(store) < 3:
                    store.append({"symbol": sym, "quarter": r["Quarter End"], "url": src, "info": info})
                done += 1
            except Exception as error:
                if len(store) < 3:
                    store.append({"symbol": sym, "url": src, "error": str(error)[:150]})
            time.sleep(PAUSE_SEC)
    return done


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
    stopped, attempted, fails_in_row, first_error, fields = "", 0, 0, "", ""
    for sym in plan:
        if time.time() - started > LIST_PHASE_SEC:
            stopped = "list phase time limit"
            break
        attempted += 1
        try:
            data = nse.get_json(SH_PATH, {"index": "equities", "symbol": sym})
            records = [r for r in F.as_list(data) if isinstance(r, dict)]
            if records and not fields:
                fields = " ".join(map(str, records[0].keys()))[:300]
            if records and len(sample["records"]) < 3:
                keep = ("date", "pr_and_prgrp", "public_val", "employeeTrusts", "xbrl", "revisedStatus", "submissionDate")
                sample["records"].append({"symbol": sym, "count": len(records), "first": {k: records[0].get(k) for k in keep}})
            rows = parse_records(sym, records, today)
            merged = merge_rows(hist.get(sym, []) + rows)        # a new fetch replaces an older one but keeps FII / DII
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

    hist.update(new_hist)
    # FII / DII: stocks whose newest quarter has no split yet come first, then the rest, most traded first
    def newest_done(sym):
        rows = sorted(hist[sym], key=lambda r: r["Quarter End"], reverse=True)
        return 1 if rows and rows[0].get("Inst Tried") else 0
    def lacks(sym):
        rows = sorted(hist[sym], key=lambda r: r["Quarter End"], reverse=True)[:INST_QUARTERS]
        return any(not r.get("Inst Tried") for r in rows)
    todo = sorted((x for x in hist if x in universe and hist[x] and lacks(x)),
                  key=lambda x: (newest_done(x), priority.get(x, 10 ** 6)))
    inst_read = fill_institutions(nse, hist, todo, started + TIME_LIMIT_SEC, sample["xbrl"])
    inst_cols = ("Promoters Chg (pp)", "FII %", "FII Chg (pp)", "DII %", "DII Chg (pp)")
    for sym in [x for x in hist if x in universe and hist[x]]:    # summary rows pick up the new FII / DII figures
        fresh = summarise(sym, hist[sym], today)
        if fresh is None:
            continue
        if sym in new_rows and new_rows[sym].get("Status") == "OK":
            new_rows[sym] = fresh
        elif sym in old.index and old.at[sym, "Status"] == "OK":
            keep = {c: old.at[sym, c] for c in SUMMARY_COLS if c != "Symbol"}
            keep.update({c: fresh[c] for c in inst_cols})
            keep["Symbol"] = sym
            new_rows[sym] = keep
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

    save_hist(hist, universe)
    try:
        if sample["records"] or sample["xbrl"]:
            open("shareholding_sample.json", "w", encoding="utf-8").write(json.dumps(sample, indent=1, default=str)[:20000])
    except Exception:
        pass

    status.update({"Host": nse.host or "none worked", "Fetched this run": attempted, "With data": counts["ok"],
                   "No data": counts["nodata"], "Errors": counts["errors"], "Stopped early": stopped, "Fields seen": fields})
    status["Note"] += (f"{int((out['Status'] == 'OK').sum())} of {len(out)} stocks have a shareholding pattern saved; "
                       f"{int(out['FII %'].astype(str).str.len().gt(0).sum() - (out['FII %'].astype(str) == 'nan').sum())} have the FII / DII split; "
                       f"{inst_read} pattern files read this run. ")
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
