"""Which NSE index each stock belongs to (Nifty 50, Next 50, Midcap 150, Smallcap 250, Microcap 250 and a few more),
checked every 15 days, with a log of who joined or left.

Runs inside daily.yml (after the price update; a failure never stops the run). Each night it first looks at when it last
checked: less than CHECK_EVERY_DAYS ago and nothing failed -> it does nothing. So the real work happens about every 15 days.

Reads NSE's public constituent lists (CSV files in the nsearchives 'content/indices' folder; unofficial use, file names are
the usual ones but NOT verified from here, so every file's result is written to the status file).

Writes (data/):
  index_members.csv            Index, Symbol        one row per stock per index (only stocks that are in stocks.csv)
  index_membership.csv         Symbol, Index Class, Indices, Checked
                               Index Class = the broadest-to-narrowest 'home' of the stock: Nifty 50, Nifty Next 50, Nifty Midcap 150,
                               Nifty Smallcap 250 or Nifty Microcap 250; 'Outside Nifty Total Market' (not in the 750 stocks) for the rest; blank if a list is missing
  index_membership_changes.csv Symbol, Date, Index, Change   (Joined / Left; grows, never shortened)
  index_membership_status.csv  per index: file, result, rows, matched, checked on

Rules: an index whose file cannot be read keeps its old members (nothing is deleted on a failed download); a list with a
suspicious row count (see EXPECTED) is rejected the same way. The first run only sets the baseline (no changes logged).
"""
import workdir  # noqa: F401  (must stay first: makes data/ the working folder)
import datetime
import io
import os
import time
import traceback

import pandas as pd

BASE = "https://nsearchives.nseindia.com/content/indices/"
# (index name, file name, expected number of stocks). Order of the first five = how a stock's 'Index Class' is chosen.
INDICES = [
    ("Nifty 50", "ind_nifty50list.csv", 50),
    ("Nifty Next 50", "ind_niftynext50list.csv", 50),
    ("Nifty Midcap 150", "ind_niftymidcap150list.csv", 150),
    ("Nifty Smallcap 250", "ind_niftysmallcap250list.csv", 250),
    ("Nifty Microcap 250", "ind_niftymicrocap250_list.csv", 250),
    ("Nifty 100", "ind_nifty100list.csv", 100),
    ("Nifty Midcap 100", "ind_niftymidcap100list.csv", 100),
    ("Nifty Smallcap 100", "ind_niftysmallcap100list.csv", 100),
    ("Nifty 500", "ind_nifty500list.csv", 500),
    ("Nifty Total Market", "ind_niftytotalmarket_list.csv", 750),     # Nifty 500 + Microcap 250
]
# Sectoral indices. Expected = None: their stock counts change, so any list of 5 to 60 stocks is accepted.
INDICES += [(n, f, None) for n, f in (
    ("Nifty Auto", "ind_niftyautolist.csv"),
    ("Nifty Bank", "ind_niftybanklist.csv"),
    ("Nifty Financial Services", "ind_niftyfinancelist.csv"),
    ("Nifty Private Bank", "ind_nifty_privatebanklist.csv"),
    ("Nifty PSU Bank", "ind_niftypsubanklist.csv"),
    ("Nifty IT", "ind_niftyitlist.csv"),
    ("Nifty Pharma", "ind_niftypharmalist.csv"),
    ("Nifty Healthcare", "ind_niftyhealthcarelist.csv"),
    ("Nifty FMCG", "ind_niftyfmcglist.csv"),
    ("Nifty Consumer Durables", "ind_niftyconsumerdurableslist.csv"),
    ("Nifty Metal", "ind_niftymetallist.csv"),
    ("Nifty Oil & Gas", "ind_niftyoilgaslist.csv"),
    ("Nifty Realty", "ind_niftyrealtylist.csv"),
    ("Nifty Media", "ind_niftymedialist.csv"),
)]
PRIMARY = [i[0] for i in INDICES[:5]]
TOLERANCE = 0.15                 # a list is accepted when its row count is within 15% of the expected count
CHECK_EVERY_DAYS = 15
PAUSE_SEC = 1.0

MEMBER_COLS = ["Index", "Symbol"]
CLASS_COLS = ["Symbol", "Index Class", "Indices", "Checked"]
CHANGE_COLS = ["Symbol", "Date", "Index", "Change"]
STATUS_COLS = ["Index", "File", "Result", "Rows", "Matched", "Checked (IST)"]
OTHER = "Outside Nifty Total Market"


def ist_now():
    return datetime.datetime.utcnow() + datetime.timedelta(hours=5, minutes=30)


def due(today):
    """True when the last full check is 15 or more days old, or something failed last time, or the files are missing."""
    if os.environ.get("FORCE_INDEX_CHECK"):
        return True
    if not (os.path.exists("index_membership_status.csv") and os.path.exists("index_members.csv")):
        return True
    st = pd.read_csv("index_membership_status.csv", dtype=str, keep_default_na=False)
    if st.empty or (st["Result"] != "OK").any():
        return True
    if {i[0] for i in INDICES} - set(st["Index"]):     # an index was added to the list: read it at once
        return True
    try:
        last = max(datetime.datetime.strptime(x[:10], "%Y-%m-%d").date() for x in st["Checked (IST)"])
    except Exception:
        return True
    return (today - last).days >= CHECK_EVERY_DAYS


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
    status = "error"
    for attempt in range(3):
        try:
            reply = session.get(url, timeout=40)
            if reply.status_code == 200 and reply.content:
                return reply.content.decode("utf-8-sig", errors="replace"), "ok"
            status = f"HTTP {reply.status_code}"
            if reply.status_code == 404:
                break
        except Exception as error:
            status = "error " + type(error).__name__
        time.sleep(3)
    return None, status


def read_symbols(text):
    lines = text.splitlines()
    start = 0
    for i, line in enumerate(lines[:20]):
        if "symbol" in line.lower():
            start = i
            break
    table = pd.read_csv(io.StringIO("\n".join(lines[start:])), dtype=str, skipinitialspace=True, index_col=False,
                        keep_default_na=False, on_bad_lines="skip")
    table.columns = [str(c).strip() for c in table.columns]
    col = next((c for c in table.columns if c.strip().lower() == "symbol"), None)
    if col is None:
        raise ValueError("no Symbol column; columns: " + "|".join(table.columns))
    return [s.strip().upper() for s in table[col].astype(str) if s.strip()]


def main():
    now = ist_now()
    today = now.date()
    if not due(today):
        print("Index membership: last check is less than", CHECK_EVERY_DAYS, "days old; nothing to do tonight.")
        return
    stocks = pd.read_csv("stocks.csv")
    stocks.columns = [c.strip() for c in stocks.columns]
    mine = sorted(set(stocks["Symbol"].astype(str).str.strip().str.upper()))
    mine_set = set(mine)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    session = make_session()

    old = pd.read_csv("index_members.csv", dtype=str, keep_default_na=False) if os.path.exists("index_members.csv") \
        else pd.DataFrame(columns=MEMBER_COLS)
    first_run = old.empty
    members = {name: set(old.loc[old["Index"] == name, "Symbol"]) for name, _, _ in INDICES}
    status_rows, changes = [], []

    for name, file, expected in INDICES:
        text, state = fetch_text(session, BASE + file)
        time.sleep(PAUSE_SEC)
        if text is None:
            status_rows.append([name, file, f"Not read ({state}); old list kept", "", "", stamp])
            continue
        try:
            symbols = read_symbols(text)
        except Exception as error:
            status_rows.append([name, file, f"Not read ({str(error)[:120]}); old list kept", "", "", stamp])
            continue
        odd = not 5 <= len(symbols) <= 60 if expected is None else abs(len(symbols) - expected) > expected * TOLERANCE
        if not symbols or odd:
            status_rows.append([name, file, f"Odd row count {len(symbols)} (expected about {expected or '5 to 60'}); old list kept", len(symbols), "", stamp])
            continue
        matched = {s for s in symbols if s in mine_set}
        before = members.get(name, set())
        if not first_run and before:
            for s in sorted(matched - before):
                changes.append([s, today.isoformat(), name, "Joined"])
            for s in sorted(before - matched):
                changes.append([s, today.isoformat(), name, "Left"])
        members[name] = matched
        status_rows.append([name, file, "OK", len(symbols), len(matched), stamp])

    # files
    long_rows = [[name, s] for name, _, _ in INDICES for s in sorted(members.get(name, set()))]
    pd.DataFrame(long_rows, columns=MEMBER_COLS).to_csv("index_members.csv", index=False)

    have_primary = all(members.get(p) for p in PRIMARY)
    rows = []
    for s in mine:
        inside = [name for name, _, _ in INDICES if s in members.get(name, set())]
        home = next((p for p in PRIMARY if s in members.get(p, set())), "")
        if not home:
            home = OTHER if have_primary else ""
        rows.append([s, home, " | ".join(inside), today.isoformat()])
    pd.DataFrame(rows, columns=CLASS_COLS).to_csv("index_membership.csv", index=False)

    if changes or not os.path.exists("index_membership_changes.csv"):
        prev = pd.read_csv("index_membership_changes.csv", dtype=str, keep_default_na=False) \
            if os.path.exists("index_membership_changes.csv") else pd.DataFrame(columns=CHANGE_COLS)
        merged = pd.concat([prev, pd.DataFrame(changes, columns=CHANGE_COLS)], ignore_index=True)
        merged = merged.drop_duplicates(CHANGE_COLS).sort_values(["Date", "Symbol"], ascending=[False, True])
        merged.to_csv("index_membership_changes.csv", index=False)
    pd.DataFrame(status_rows, columns=STATUS_COLS).to_csv("index_membership_status.csv", index=False)
    ok = sum(1 for r in status_rows if r[2] == "OK")
    print(f"Index membership: {ok} of {len(INDICES)} lists read; {len(changes)} changes logged" + (" (first run: baseline only)" if first_run else ""))
    for r in status_rows:
        if r[2] != "OK":
            print("  ", r[0], "-", r[2])


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("Index membership step failed; the rest of the run is not affected.")
