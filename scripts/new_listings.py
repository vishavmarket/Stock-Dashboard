"""New listings (IPOs and other new symbols) that are not in stocks.csv yet.

A SEPARATE step that runs inside the financials workflow. It only writes:
  new_listings.csv         recent main-board listings missing from stocks.csv, with a suggested NSE classification
  ipo_tracking.csv         recent main-board listings that ARE in stocks.csv (feeds the IPO tracking tab: listing date)
  not_in_list.csv          every main-board symbol that is not in stocks.csv (recent and older), newest first
  new_listings_status.csv  what this run did
  new_listings_sample.json a raw classification record from NSE, so field names can be checked

How it works:
  1. NSE's official list of all listed equities (EQUITY_L.csv) is downloaded
  2. symbols in series EQ, BE or BZ (main board) that are not in stocks.csv and were listed within NEW_DAYS are kept
     (older symbols missing from stocks.csv were left out on purpose and are ignored; they are still listed in not_in_list.csv)
     Rights entitlements (symbol ending -RE1, name ending -RE) are never counted or listed.
  3. for the newest ones, NSE's quote feed gives the four-tier classification (macro-economic sector, sector,
     industry, basic industry); each is matched to the exact spelling already used in stocks.csv

Nothing is ever added to stocks.csv by this script: you (or Claude, on your yes) copy the rows over.
NSE's feeds are unofficial for this use. Every failure is caught and written to the status file.
"""
import workdir  # noqa: F401  (must stay first: makes data/ the working folder)
import io
import json
import re
import sys
import time
import traceback

import numpy as np
import pandas as pd

import financials as F

# =====================================================================
# SETTINGS - change only the numbers in this block
# =====================================================================
LIST_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
QUOTE_PATH = "/api/quote-equity"
MAIN_BOARD_SERIES = {"EQ", "BE", "BZ"}
NEW_DAYS = 400                # a symbol listed within this many days and missing from stocks.csv is "new"
MAX_CLASSIFY = 200            # classification and market value are looked up for at most this many (newest first)
MIN_MCAP_CR = 100             # shown in the page: listings with a known market cap below this are not considered (set in index.html too)
TIME_LIMIT_SEC = 10 * 60
PAUSE_SEC = 0.5

COLS = ["Symbol", "Company Name", "Series", "Listing Date", "Days Since Listing", "Macro-Economic Sector", "Sector",
        "Industry", "Basic Industry", "Class Check", "ISIN", "Listing Type", "Market Cap (Cr)"]
STATUS_COLS = ["Run finished (IST)", "Symbols in NSE list", "Main board", "Missing from stocks.csv", "Listed recently",
               "Classified", "Spelling to check", "Note", "Tracked IPOs", "Moved from SME list", "Rights entitlements left out"]
TIERS = ["Macro-Economic Sector", "Sector", "Industry", "Basic Industry"]
IPO_COLS = ["Symbol", "Company Name", "Series", "Listing Date", "Days Since Listing", "ISIN", "Listing Type"]
MIGRATION_PATH = "/static/companies-listing/raising-capital-public-issues-emerge-selecting-a-migration-to-main-board"
DATE_RE = r"\d{1,2}-[A-Za-z]{3}-\d{4}"
SYM_RE = r"[A-Z0-9&\-]{2,20}"


def is_rights_entitlement(symbol, name=""):
    """Rights entitlements (symbol like CAMLIN-RE1, name ending -RE) are not shares: they are left out everywhere."""
    sym, nm = str(symbol or "").strip().upper(), str(name or "").strip().upper()
    return bool(re.search(r"-RE\d*$", sym) or re.search(r"[-\s]RE\d*$", nm) or "RIGHTS ENTITLEMENT" in nm)



def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def parse_migrated(html):
    """Symbols NSE says moved from its SME platform (Emerge) to the main board, from the HTML of NSE's migration page.
    Reads table rows (a symbol cell and a dd-Mon-yyyy date cell) and, as a fallback, '| name | SYMBOL | date |' text rows.
    Returns {SYMBOL: date}."""
    out = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S | re.I):
        cells = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", c)).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S | re.I)]
        dates = [c for c in cells if re.fullmatch(DATE_RE, c)]
        syms = [c for c in cells if re.fullmatch(SYM_RE, c) and not re.fullmatch(DATE_RE, c)]
        if dates and syms:
            out[syms[0]] = dates[0]
    for sym, date in re.findall(r"\|\s*(" + SYM_RE + r")\s*\|\s*(" + DATE_RE + r")\s*\|", html):
        out.setdefault(sym, date)
    return out


def read_migrated(nse):
    """NSE's list of companies that moved from SME to the main board. Empty dict if the page cannot be read."""
    for host in ("https://www.nseindia.com", "https://www.nseindia.in"):
        try:
            try:
                nse.warm(host)
            except Exception:
                pass
            content = nse.get_bytes(host + MIGRATION_PATH)
            if content:
                found = parse_migrated(content.decode("utf-8", errors="ignore"))
                if found:
                    return found
        except Exception:
            continue
    return {}


def read_list(nse):
    content = nse.get_bytes(LIST_URL)
    df = pd.read_csv(io.BytesIO(content), dtype=str).fillna("")
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df


def market_cap_cr(data):
    """Market value in rupees crore from NSE's quote record: issued shares x last price. None when a field is missing.
    (Field names securityInfo.issuedSize and priceInfo.lastPrice are NSE's usual ones; unverified here, so the raw
    values are kept in new_listings_sample.json to check.)"""
    try:
        shares = F.to_float((data.get("securityInfo") or {}).get("issuedSize"))
        price = F.to_float((data.get("priceInfo") or {}).get("lastPrice"))
        if np.isnan(shares) or np.isnan(price) or shares <= 0 or price <= 0:
            return None
        return round(shares * price / 1e7, 1)
    except Exception:
        return None


def classification(nse, sym, spellings, sample):
    """NSE quote feed -> the four tiers, matched to the spellings in stocks.csv. Returns (dict, check text)."""
    data = nse.get_json(QUOTE_PATH, {"symbol": sym})
    mcap = market_cap_cr(data)
    info = data.get("industryInfo") if isinstance(data, dict) else None
    if not isinstance(info, dict):
        return {"_mcap": mcap}, "No suggestion"
    if len(sample) < 2:
        sample.append({"symbol": sym, "industryInfo": info,
                       "securityInfo": data.get("securityInfo") if isinstance(data, dict) else None,
                       "priceInfo_lastPrice": (data.get("priceInfo") or {}).get("lastPrice") if isinstance(data, dict) else None})
    keys = list(info.keys())
    wanted = {"Macro-Economic Sector": F.pick_key(keys, ["macro"], "macro"),
              "Sector": F.pick_key(keys, ["sector"], "sector"),
              "Industry": F.pick_key(keys, ["industry"], None),
              "Basic Industry": F.pick_key(keys, ["basicIndustry", "basic_industry"], "basic")}
    out, check = {"_mcap": mcap}, "OK"
    for tier in TIERS:
        raw = str(info.get(wanted[tier]) or "").strip() if wanted[tier] else ""
        if not raw or raw == "-":
            out[tier], check = "", "No suggestion" if check == "OK" else check
            continue
        match = spellings[tier].get(norm(raw))
        if match:
            out[tier] = match
        else:
            out[tier], check = raw, "Check spelling"      # a new name NSE uses that stocks.csv does not have yet
    return out, check


def main():
    started = time.time()
    today = F.today_ist()
    status = {"Note": ""}
    stocks = pd.read_csv("stocks.csv")
    stocks.columns = [c.strip() for c in stocks.columns]
    have = {str(s).strip().upper() for s in stocks["Symbol"]}
    spellings = {t: {norm(v): v for v in stocks[t].dropna().astype(str).unique()} for t in TIERS if t in stocks.columns}
    for t in TIERS:
        spellings.setdefault(t, {})

    nse = F.Nse()
    df = read_list(nse)
    status["Symbols in NSE list"] = len(df)
    series_col = F.pick_key(df.columns, ["SERIES"], "series")
    date_col = F.pick_key(df.columns, ["DATE OF LISTING"], "listing")
    name_col = F.pick_key(df.columns, ["NAME OF COMPANY"], "name")
    isin_col = F.pick_key(df.columns, ["ISIN NUMBER"], "isin")
    main_board = df[df[series_col].str.strip().isin(MAIN_BOARD_SERIES)].copy()
    rights = main_board.apply(lambda r: is_rights_entitlement(r["SYMBOL"], r[name_col]), axis=1)
    status["Rights entitlements left out"] = int(rights.sum())
    main_board = main_board[~rights].copy()
    status["Main board"] = len(main_board)
    main_board["_sym"] = main_board["SYMBOL"].str.strip().str.upper()
    main_board["_date"] = pd.to_datetime(main_board[date_col].str.strip(), format="%d-%b-%Y", errors="coerce")
    missing = main_board[~main_board["_sym"].isin(have)]
    status["Missing from stocks.csv"] = len(missing)
    # every main-board symbol that is not in stocks.csv, so you can see what the "not in your list" number is made of
    other = missing.sort_values("_date", ascending=False)
    pd.DataFrame({"Symbol": other["_sym"], "Company Name": other[name_col].str.strip(), "Series": other[series_col].str.strip(),
                  "Listing Date": other["_date"].dt.date.astype(str).replace("NaT", ""),
                  "Days Since Listing": (pd.Timestamp(today) - other["_date"]).dt.days,
                  "ISIN": other[isin_col].str.strip() if isin_col else ""}
                 ).to_csv("not_in_list.csv", index=False)
    recent = missing[missing["_date"] >= pd.Timestamp(today) - pd.Timedelta(days=NEW_DAYS)].sort_values("_date", ascending=False)
    status["Listed recently"] = len(recent)

    migrated = read_migrated(nse)
    status["Moved from SME list"] = len(migrated)
    if not migrated:
        status["Note"] += "NSE's SME-to-main-board list could not be read, so moved stocks are not labelled. "
    kind = lambda sym: ("Moved from SME" if sym in migrated else "New listing") if migrated else ""

    # recent listings already in stocks.csv: these are the ones to follow in the IPO tracking tab
    tracked = main_board[main_board["_sym"].isin(have) &
                         (main_board["_date"] >= pd.Timestamp(today) - pd.Timedelta(days=NEW_DAYS))].sort_values("_date", ascending=False)
    ipo_rows = [{"Symbol": r["_sym"], "Company Name": str(r[name_col]).strip(), "Series": str(r[series_col]).strip(),
                 "Listing Date": r["_date"].date().isoformat(), "Days Since Listing": (pd.Timestamp(today) - r["_date"]).days,
                 "ISIN": str(r[isin_col]).strip() if isin_col else "", "Listing Type": kind(r["_sym"])} for _, r in tracked.iterrows()]
    pd.DataFrame(ipo_rows, columns=IPO_COLS).to_csv("ipo_tracking.csv", index=False)
    status["Tracked IPOs"] = len(ipo_rows)

    rows, sample, classified, to_check = [], [], 0, 0
    for i, (_, r) in enumerate(recent.iterrows()):
        sym = r["_sym"]
        tiers, check, mcap = {t: "" for t in TIERS}, "Not looked up", None
        if i < MAX_CLASSIFY and time.time() - started < TIME_LIMIT_SEC:
            try:
                tiers, check = classification(nse, sym, spellings, sample)
                mcap = tiers.get("_mcap")
                tiers = {t: tiers.get(t, "") for t in TIERS}
            except Exception as error:
                check = "No suggestion"
                status["Note"] = status["Note"] or f"Classification lookup failed for {sym}: {str(error)[:120]}. "
            time.sleep(PAUSE_SEC)
        classified += 1 if check == "OK" else 0
        to_check += 1 if check == "Check spelling" else 0
        rows.append({"Symbol": sym, "Company Name": str(r[name_col]).strip(), "Series": str(r[series_col]).strip(),
                     "Listing Date": r["_date"].date().isoformat(), "Days Since Listing": (pd.Timestamp(today) - r["_date"]).days,
                     **tiers, "Class Check": check, "ISIN": str(r[isin_col]).strip() if isin_col else "", "Listing Type": kind(sym),
                     "Market Cap (Cr)": "" if mcap is None else mcap})
    pd.DataFrame(rows, columns=COLS).to_csv("new_listings.csv", index=False)
    if sample:
        open("new_listings_sample.json", "w", encoding="utf-8").write(json.dumps(sample, indent=1, default=str)[:8000])
    status.update({"Classified": classified, "Spelling to check": to_check})
    row = {c: status.get(c, "") for c in STATUS_COLS}
    row["Run finished (IST)"] = F.ist_now().strftime("%Y-%m-%d %H:%M")
    pd.DataFrame([row], columns=STATUS_COLS).to_csv("new_listings_status.csv", index=False)
    print("New listings status:", status)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        traceback.print_exc()
        try:
            pd.DataFrame([{"Run finished (IST)": F.ist_now().strftime("%Y-%m-%d %H:%M"),
                           "Note": f"Run failed: {error}"[:300]}], columns=STATUS_COLS).to_csv("new_listings_status.csv", index=False)
        except Exception:
            pass
    sys.exit(0)
