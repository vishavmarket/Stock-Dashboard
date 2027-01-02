"""Diagnostic only: writes the raw figure names inside a few companies' NSE results files to xbrl_peek.json.
Symbols come from data/peek_symbols.txt (one per line). No file = nothing to do. Changes nothing else."""
import workdir  # noqa: F401  (must stay first: makes data/ the working folder)
import json
import os
import time
import xml.etree.ElementTree as ET

import financials as fin


def facts(content):
    """{"start..end": {element: value}} for every context that has no extra dimensions."""
    root = ET.fromstring(content)
    ctx = {}
    for el in root.iter():
        if fin.local(el.tag) != "context":
            continue
        start = end = ""
        dims = False
        for sub in el.iter():
            name = fin.local(sub.tag)
            if name == "startDate":
                start = (sub.text or "").strip()
            elif name in ("endDate", "instant"):
                end = (sub.text or "").strip()
            elif name in ("explicitMember", "typedMember"):
                dims = True
        if not dims:
            ctx[el.get("id")] = f"{start}..{end}"
    out = {}
    for el in root.iter():
        ref, text = el.get("contextRef"), (el.text or "").strip()
        if ref in ctx and text:
            out.setdefault(ctx[ref], {})[fin.local(el.tag)] = text[:60]
    return out


def main():
    if not os.path.exists("peek_symbols.txt"):
        return
    symbols = [s.strip().upper() for s in open("peek_symbols.txt", encoding="utf-8") if s.strip()]
    nse, result = fin.Nse(), {}
    for sym in symbols:
        try:
            filings = [fin.norm_filing(r) for r in fin.list_filings(nse, symbol=sym)]
            chosen, basis = fin.choose_files(filings)
            files = []
            for f in [chosen[0]] + [c for c in chosen[1:] if c["qe"].month == 3][:1] if chosen else []:
                files.append({"qe": f["qe"].date().isoformat(), "basis": f["basis"], "url": f["xbrl"],
                              "facts": facts(nse.get_bytes(f["xbrl"]))})
                time.sleep(fin.PAUSE_SEC)
            result[sym] = files
        except Exception as error:
            result[sym] = {"error": str(error)[:200]}
    with open("xbrl_peek.json", "w", encoding="utf-8") as out:
        json.dump(result, out, indent=1)
    print("Peeked:", ", ".join(result))


if __name__ == "__main__":
    main()
