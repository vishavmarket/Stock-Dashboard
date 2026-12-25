"""Imported first by every script: makes the data/ folder the working folder.

All the scripts read and write files by plain name (stocks.csv, stocks_rs.csv, fin/hist_A.csv ...).
Those names now mean the files inside the data/ folder of the repository, wherever the script is started from.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository folder
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)
os.chdir(DATA)
