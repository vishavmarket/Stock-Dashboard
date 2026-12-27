# Stock-Dashboard

Personal, free NSE stock screener. Site: https://vishavmarket.github.io/Stock-Dashboard/

## Folders

| Folder / file | What is in it |
|---|---|
| `index.html`, `manifest.json`, `icon.svg`, `sw.js` | The website (must stay in the main folder) |
| `scripts/` | Python programs: `update.py` (prices, ranks), `breadth.py`, `quadrant.py` (weekend verdict), `price_bands.py` (circuit bands), `index_membership.py` (Nifty index lists, every 15 days), `fiidii.py`, `financials.py`, `shareholding.py`, `new_listings.py`, `add_stocks.py`, and `workdir.py` (makes `data/` the working folder) |
| `data/` | All CSV and JSON files the programs write, plus your stock list `stocks.csv`; quarterly history files are in `data/fin/` |
| `.github/workflows/` | `daily.yml` (prices), `financials.yml` (results, shareholding, new listings), `add_stocks.yml` (add stocks from the website) |
| `.github/financials_run.txt` | Changing this file starts the financials job |

The Python programs read and write files by plain name; `workdir.py` points that name at the `data/` folder.
