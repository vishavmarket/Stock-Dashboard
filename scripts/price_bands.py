"""Circuit limits (NSE price bands) for every stock in stocks.csv, plus a log of band changes.

Runs nightly inside daily.yml (after the price update; a failure never stops the run).
Reads two public NSE archive files (unofficial use; either can be missing on a given day):
  sec_list_DDMMYYYY.csv       complete list of price bands (newest file in the last 7 days is used)
  eq_band_changes_DDMMYYYY.csv  bands revised on that day (only published on days with changes)
Writes (data/):
  price_bands.csv         Symbol, Price Band, Band %, Series, File Date, Last Change Date, Previous Band
  price_band_changes.csv  Symbol, Change Date, Old Band, New Band, Source, Remarks   (grows; never shortened)
  price_bands_status.csv  what this run did (and the column names NSE used, so a wrong guess is easy to see)

A band is the daily limit: 2, 5, 10 or 20 (% of the previous close). "No band" stocks (for example shares with
futures and options) have no fixed limit; NSE applies a flexible 10% band to those, which is not part of this list.
Changes come from NSE's change file and, as a back-up, from comparing tonight's list with the last saved one.

Inputs: stocks.csv (symbols). Edge cases: header names are searched, not assumed; unknown band text is kept as it is.
"""
import workdir  # noqa: F401  (must stay first: makes data/ the working folder)
import datetime
import io
import os
import re
import time
import traceback

import pandas as pd

LIST_URL = "https://nsearchives.nseindia.com/content/equities/sec_list_{d}.csv"
CHANGE_URL = "https://nsearchives.nseindia.com/content/equities/eq_band_changes_{d}.csv"
LIST_LOOKBACK_DAYS = 7
FIRST_RUN_BACKFILL_DAYS = 45       # how far back the change files are read the first time
NORMAL_LOOKBACK_DAYS = 10          # and on every later run (covers a few missed nights)
PAUSE_SEC = 0.5
SERIES_ORDER = ["EQ", "BE", "BZ", "SM", "ST", "SZ"]

BAND_COLS = ["Symbol", "Price Band", "Band %", "Series", "File Date", "Last Change Date", "Previous Band"]
CHANGE_COLS = ["Symbol", "Change Date", "Old Band", "New Band", "Source", "Remarks"]
STATUS_COLS = ["Run finished (IST)", "Band file date", "Rows in band file", "Stocks matched", "Change files read",
               "New changes logged", "Note"]


def ist_now():
    return datetime.datetime.utcnow() + datetime.timedelta(hours=5, minutes=30)


def make_session():
    import requests
    session = requests.Session()
    session.headers.update({
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
        "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9", "Referer": "https://www.nseindia.com/"})
    try:
        session.get("https://www.nseindia.com", timeout=20)
    except Exception:
        pass
    return session


def fetch_text(session, url):
    """Returns (text or None, status). 404 means NSE did not publish that file."""
    for attempt in range(3):
        try:
            reply = session.get(url, timeout=40)
            if reply.status_code == 404:
                return None, "404"
            if reply.status_code == 200 and reply.content:
                return reply.content.decode("utf-8-sig", errors="replace"), "ok"
            status = str(reply.status_code)
        except Exception as error:
            status = "error " + type(error).__name__
        time.sleep(3)
    return None, status


def norm_band(value):
    """'20', '20.0', '20%' -> '20%'; 'No Band' and friends -> 'No band'; anything else is kept as written."""
    text = str(value if value is not None else "").strip()
    if text == "" or text.lower() == "nan":
        return ""
    if re.search(r"no\s*band|^nb$|^-+$|^na$|^n/a$", text, re.I):
        return "No band"
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%?", text)
    if m:
        number = float(m.group(1))
        return f"{number:g}%"
    return text


def band_number(text):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)%", text or "")
    return m.group(1) if m else ""


def read_table(text, want):
    """Parse a CSV whose header names are searched for. want: {key: substring that must appear in the header name}.
    Returns (DataFrame with those keys, list of header names). The header row is the first line that has the 'symbol' column."""
    lines = text.splitlines()
    start = 0
    for i, line in enumerate(lines[:30]):
        if "symbol" in line.lower():
            start = i
            break
    table = pd.read_csv(io.StringIO("\n".join(lines[start:])), dtype=str, skipinitialspace=True, index_col=False,
                        keep_default_na=False, on_bad_lines="skip")
    table.columns = [str(c).strip() for c in table.columns]
    names = list(table.columns)
    picked = {}
    for key, needle in want.items():
        found = [c for c in names if needle in c.lower().replace("_", " ")]
        if key == "old" and not found:            # NSE's real change file names its columns From and To
            found = [c for c in names if c.strip().lower() == "from"]
        if key == "new" and not found:
            found = [c for c in names if c.strip().lower() == "to"]
        if key == "band":      # a change file also has OLD / NEW band columns; the list has just one
            found = [c for c in found if "old" not in c.lower() and "new" not in c.lower()] or found
        picked[key] = found[0] if found else None
    return table, names, picked


def parse_date(text):
    text = str(text or "").strip()
    for fmt in ("%d-%b-%Y", "%d-%B-%Y", "%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return ""


def main():
    note = []
    changes_read = 0
    stocks = pd.read_csv("stocks.csv")
    stocks.columns = [c.strip() for c in stocks.columns]
    mine = set(stocks["Symbol"].astype(str).str.strip().str.upper())
    today = ist_now().date()
    session = make_session()

    # ---- 1. complete list of bands ----
    bands, file_date, rows_in_file = None, "", 0
    for back in range(LIST_LOOKBACK_DAYS + 1):
        day = today - datetime.timedelta(days=back)
        if day.weekday() >= 5:
            continue
        text, status = fetch_text(session, LIST_URL.format(d=f"{day:%d%m%Y}"))
        if text is None:
            if status != "404":
                note.append(f"{day:%d %b} list: {status}")
            time.sleep(PAUSE_SEC)
            continue
        table, names, picked = read_table(text, {"symbol": "symbol", "series": "series", "band": "band"})
        rows_in_file = len(table)
        if not picked["symbol"] or not picked["band"]:
            note.append(f"band list {day:%d %b} has no band column; columns: {'|'.join(names)}")
            break
        file_date = day.isoformat()
        table["Symbol"] = table[picked["symbol"]].astype(str).str.strip().str.upper()
        table["Series"] = table[picked["series"]].astype(str).str.strip().str.upper() if picked["series"] else ""
        table["Price Band"] = table[picked["band"]].map(norm_band)
        table = table[table["Symbol"].isin(mine)]
        rank = {s: i for i, s in enumerate(SERIES_ORDER)}
        table = table.assign(_r=table["Series"].map(lambda s: rank.get(s, 99))).sort_values("_r").drop_duplicates("Symbol")
        bands = table[["Symbol", "Price Band", "Series"]].copy()
        break
    if bands is None:
        note.append("no price band list could be read")

    # ---- 2. change log ----
    log = pd.DataFrame(columns=CHANGE_COLS)
    first_run = not os.path.exists("price_band_changes.csv")
    if not first_run:
        log = pd.read_csv("price_band_changes.csv", dtype=str, keep_default_na=False).reindex(columns=CHANGE_COLS)
        first_run = log.empty                  # an empty log means the long look-back has not produced anything yet
    lookback = FIRST_RUN_BACKFILL_DAYS if first_run else NORMAL_LOOKBACK_DAYS
    new_rows = []
    for back in range(lookback + 1):
        day = today - datetime.timedelta(days=back)
        if day.weekday() >= 5:
            continue
        text, status = fetch_text(session, CHANGE_URL.format(d=f"{day:%d%m%Y}"))
        time.sleep(PAUSE_SEC)
        if text is None:
            continue
        changes_read += 1
        try:
            table, names, picked = read_table(text, {"symbol": "symbol", "date": "date", "old": "old", "new": "new", "remarks": "remark"})
        except Exception:
            note.append(f"change file {day:%d %b} unreadable")
            continue
        if not picked["symbol"] or not picked["new"]:
            if not any("columns:" in n for n in note):
                note.append(f"change file {day:%d %b} columns: {'|'.join(names)}")
            continue
        shown = 0
        for _, r in table.iterrows():
            sym = str(r[picked["symbol"]]).strip().upper()
            if sym not in mine:
                continue
            old_v = norm_band(r[picked["old"]]) if picked["old"] else ""
            new_v = norm_band(r[picked["new"]])
            if (old_v and band_number(old_v) == "" and old_v != "No band") or (band_number(new_v) == "" and new_v != "No band"):
                if not any("not bands" in n for n in note):
                    note.append(f"change file {day:%d %b}: From/To are not bands (e.g. {old_v!r} -> {new_v!r}); skipped")
                continue
            when = parse_date(r[picked["date"]]) if picked["date"] else ""
            new_rows.append({"Symbol": sym, "Change Date": when or day.isoformat(),
                             "Old Band": norm_band(r[picked["old"]]) if picked["old"] else "",
                             "New Band": norm_band(r[picked["new"]]), "Source": "NSE change file",
                             "Remarks": str(r[picked["remarks"]]).strip() if picked["remarks"] else ""})

    # ---- 3. back-up: compare tonight's list with the last saved list ----
    if bands is not None and os.path.exists("price_bands.csv"):
        old = pd.read_csv("price_bands.csv", dtype=str, keep_default_na=False)
        old_map = dict(zip(old["Symbol"], old["Price Band"]))
        old_date = old["File Date"].iloc[0] if len(old) else ""
        if old_date and old_date != file_date:
            known = {(r["Symbol"], r["New Band"]) for r in new_rows}
            known |= set(zip(log["Symbol"], log["New Band"]))
            for sym, band in zip(bands["Symbol"], bands["Price Band"]):
                before = old_map.get(sym)
                if before is not None and before != band and band != "" and (sym, band) not in known:
                    new_rows.append({"Symbol": sym, "Change Date": file_date, "Old Band": before, "New Band": band,
                                     "Source": "Our nightly comparison", "Remarks": ""})

    added = 0
    if new_rows:
        add = pd.DataFrame(new_rows, columns=CHANGE_COLS)
        key = ["Symbol", "Change Date", "Old Band", "New Band"]
        merged = pd.concat([log, add], ignore_index=True).drop_duplicates(key, keep="first")
        added = len(merged) - len(log)
        log = merged
    if first_run or added:
        log.sort_values(["Change Date", "Symbol"], ascending=[False, True]).to_csv("price_band_changes.csv", index=False)

    # ---- 4. write the band table ----
    matched = 0
    if bands is not None:
        last = {}
        for _, r in log.sort_values("Change Date").iterrows():
            last[r["Symbol"]] = (r["Change Date"], r["Old Band"])
        bands["Band %"] = bands["Price Band"].map(band_number)
        bands["File Date"] = file_date
        bands["Last Change Date"] = bands["Symbol"].map(lambda s: last.get(s, ("", ""))[0])
        bands["Previous Band"] = bands["Symbol"].map(lambda s: last.get(s, ("", ""))[1])
        bands[BAND_COLS].sort_values("Symbol").to_csv("price_bands.csv", index=False)
        matched = len(bands)

    pd.DataFrame([{
        "Run finished (IST)": ist_now().strftime("%Y-%m-%d %H:%M"), "Band file date": file_date, "Rows in band file": rows_in_file,
        "Stocks matched": matched, "Change files read": changes_read, "New changes logged": added,
        "Note": "; ".join(note) if note else "OK"}], columns=STATUS_COLS).to_csv("price_bands_status.csv", index=False)
    print("Price bands:", matched, "stocks matched; change files read:", changes_read, "; new changes:", added, "; note:", note or "OK")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("Price band step failed; the rest of the run is not affected.")
