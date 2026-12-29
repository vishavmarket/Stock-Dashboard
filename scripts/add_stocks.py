"""Adds stocks to stocks.csv from a GitHub issue opened by the dashboard's "Add to stock list" button.

Run by .github/workflows/add_stocks.yml with the issue text in the environment variable ISSUE_BODY
(never pasted into a shell command, so the text cannot run as code).

Rules (anything else is rejected and explained in the reply that goes back on the issue):
  - each line is: S. No., Macro-Economic Sector, Sector, Industry, Basic Industry, Symbol, Company Name
  - the symbol is capital letters, digits, & or - (1 to 20 characters) and is not already in stocks.csv
  - each of the four tiers must be a name already used in stocks.csv, in the same macro > sector > industry > basic industry path
  - S. No. is ignored: new rows are numbered after the highest number in stocks.csv
Only appends to the end of stocks.csv; existing lines are left exactly as they are.
Writes add_stocks_result.md (the reply text) and add_stocks_added.txt (symbols added, one per line).
"""
import workdir  # noqa: F401  (must stay first: makes data/ the working folder)
import csv
import io
import os
import re
import sys

STOCKS = "stocks.csv"
TIERS = ["Macro-Economic Sector", "Sector", "Industry", "Basic Industry"]
SYMBOL_OK = re.compile(r"^[A-Z0-9&\-]{1,20}$")
MAX_ROWS = 60


def read_rows(text):
    """Lines inside the ```csv block (nothing if there is no block), header lines skipped."""
    m = re.search(r"```[a-zA-Z]*\s*\n(.*?)```", text, re.S)
    if not m:
        return []
    block = m.group(1)
    rows = []
    for fields in csv.reader(io.StringIO(block)):
        if not fields or all(not f.strip() for f in fields):
            continue
        if fields[0].strip().lower().startswith("s. no"):
            continue
        rows.append([f.strip() for f in fields])
    return rows


def main():
    body = os.environ.get("ISSUE_BODY", "")
    raw = open(STOCKS, "rb").read()
    text = raw.decode("utf-8-sig")
    eol = "\r\n" if "\r\n" in text else "\n"
    existing = list(csv.DictReader(io.StringIO(text)))
    header = [h.strip() for h in next(csv.reader(io.StringIO(text)))]
    need = ["S. No."] + TIERS + ["Symbol", "Company Name"]
    if header[:len(need)] != need:
        print("stocks.csv header is not what this script expects:", header)
        sys.exit(1)
    have = {str(r["Symbol"]).strip().upper() for r in existing}
    paths = {tuple(str(r[t]).strip() for t in TIERS) for r in existing}
    known = [{p[i] for p in paths} for i in range(4)]
    last_no = 0
    for r in existing:
        try:
            last_no = max(last_no, int(float(r["S. No."])))
        except (TypeError, ValueError):
            pass

    rows = read_rows(body)
    added, rejected = [], []
    if not rows:
        rejected.append(("(none)", "No stock lines found in the request."))
    if len(rows) > MAX_ROWS:
        rejected.append(("(too many)", f"{len(rows)} lines sent; at most {MAX_ROWS} are accepted at a time."))
        rows = []
    for f in rows:
        sym = f[5].upper() if len(f) > 5 else (f[0] if f else "?")
        if len(f) != 7:
            rejected.append((sym, f"expected 7 columns, got {len(f)}"))
            continue
        tiers = tuple(f[1:5])
        company = f[6]
        if not SYMBOL_OK.match(sym):
            rejected.append((sym, "symbol must be capital letters, digits, & or -"))
        elif re.search(r"-RE\d*$", sym):
            rejected.append((sym, "rights entitlements are not added"))
        elif sym in have:
            rejected.append((sym, "already in stocks.csv"))
        elif not company or len(company) > 120 or re.search(r"[\r\n]", company):
            rejected.append((sym, "company name is empty or too long"))
        elif any(not t for t in tiers):
            rejected.append((sym, "all four classification levels are needed"))
        elif any(tiers[i] not in known[i] for i in range(4)):
            rejected.append((sym, "a classification name is not used anywhere in stocks.csv"))
        elif tiers not in paths:
            rejected.append((sym, "that combination of the four levels does not exist in stocks.csv"))
        else:
            last_no += 1
            added.append([last_no, *tiers, sym, company])
            have.add(sym)

    if added:
        out = io.StringIO()
        csv.writer(out, lineterminator=eol).writerows(added)
        data = out.getvalue().encode("utf-8")
        prefix = b"" if raw.endswith(b"\n") else eol.encode()
        with open(STOCKS, "ab") as fh:
            fh.write(prefix + data)
    open("add_stocks_added.txt", "w").write("\n".join(a[5] for a in added) + ("\n" if added else ""))

    lines = []
    if added:
        lines.append(f"Added {len(added)} stock(s) to stocks.csv: " + ", ".join(f"{a[5]} (no. {a[0]})" for a in added) + ".")
        lines.append("The price update and the financials update are being started. The stocks show in the IPO tracking tab once the price update has finished.")
    if rejected:
        lines.append("Not added:")
        lines += [f"- {s}: {why}" for s, why in rejected]
    if not added and not rejected:
        lines.append("Nothing to add.")
    open("add_stocks_result.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
