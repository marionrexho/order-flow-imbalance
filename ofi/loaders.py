"""Read raw data into the standard (quotes, trades) format described in ofi.py."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- LOBSTER
# LOBSTER sample files come in pairs, e.g.
#   AAPL_2012-06-21_34200000_57600000_message_1.csv
#   AAPL_2012-06-21_34200000_57600000_orderbook_1.csv
# Row i of the order book file is the state of the book AFTER message i.
#
# Message columns: time (seconds after midnight), type, order id, size, price, direction
#   type 1 new limit order, 2 partial cancel, 3 full cancel, 4 visible execution,
#        5 hidden execution, 6 cross trade (auction), 7 trading halt
#   direction  1 = buy limit order, -1 = sell limit order
# Order book columns: ask price 1, ask size 1, bid price 1, bid size 1, (deeper levels...)
# Prices are dollars x 10000. Empty levels use dummy prices (+-9999999999).

LOBSTER_PRICE_SCALE = 10_000
_DUMMY = 9_999_999_999


def load_lobster(message_file: str | Path, orderbook_file: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    message_file, orderbook_file = Path(message_file), Path(orderbook_file)
    date = re.search(r"\d{4}-\d{2}-\d{2}", message_file.name)
    if not date:
        raise ValueError(f"Can't find a date in {message_file.name}")
    day = pd.Timestamp(date.group(0))

    msg = pd.read_csv(message_file, header=None, usecols=range(6),
                      names=["sec", "type", "order_id", "size", "price", "direction"])
    book = pd.read_csv(orderbook_file, header=None, usecols=range(4),
                       names=["ask_px", "ask_sz", "bid_px", "bid_sz"])
    if len(msg) != len(book):
        raise ValueError("message and order book files have different lengths")

    time = day + pd.to_timedelta(msg["sec"], unit="s")

    # A trading halt starts a new segment so OFI is never computed across it.
    segment = (msg["type"] == 7).cumsum()

    quotes = pd.DataFrame({
        "time": time,
        "bid_px": book["bid_px"] / LOBSTER_PRICE_SCALE,
        "bid_sz": book["bid_sz"].astype(float),
        "ask_px": book["ask_px"] / LOBSTER_PRICE_SCALE,
        "ask_sz": book["ask_sz"].astype(float),
        "segment": segment,
    })
    empty = (book["ask_px"].abs() >= _DUMMY) | (book["bid_px"].abs() >= _DUMMY)
    quotes = quotes[~empty & (msg["type"] != 7)]
    quotes = quotes[quotes["bid_px"] < quotes["ask_px"]]

    # Keep only rows where the top of the book changed. Rows deeper in the book
    # contribute e_n = 0 anyway, so this changes nothing except file size.
    top = quotes[["bid_px", "bid_sz", "ask_px", "ask_sz", "segment"]]
    changed = (top != top.shift()).any(axis=1)
    quotes = quotes[changed].reset_index(drop=True)

    # Executions: a buy limit order (direction 1) being executed means a seller
    # was the aggressor, so the trade sign is the opposite of direction.
    ex = msg[msg["type"].isin([4, 5])]
    trades = pd.DataFrame({
        "time": time[ex.index],
        "size": ex["size"].astype(float),
        "sign": -ex["direction"].astype(int),
    }).reset_index(drop=True)
    return quotes, trades


def find_lobster_pairs(folder: str | Path) -> list[tuple[Path, Path]]:
    """Find every (message, orderbook) file pair in a folder."""
    folder = Path(folder)
    pairs = []
    for m in sorted(folder.glob("*_message_*.csv")):
        ob = m.with_name(m.name.replace("_message_", "_orderbook_"))
        if ob.exists():
            pairs.append((m, ob))
    return pairs


# ---------------------------------------------------------------- Coinbase
# Files written by scripts/record_coinbase.py:
#   <data_dir>/<PRODUCT>/quotes_YYYY-MM-DD.csv.gz
#   <data_dir>/<PRODUCT>/trades_YYYY-MM-DD.csv.gz

def load_coinbase(data_dir: str | Path, product: str,
                  start: str | None = None, end: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load recorded Coinbase data for one product, optionally between two dates (inclusive)."""
    folder = Path(data_dir) / product

    def in_range(path: Path) -> bool:
        d = path.name.split("_")[-1].split(".")[0]
        return (start is None or d >= start) and (end is None or d <= end)

    qfiles = sorted(f for f in folder.glob("quotes_*.csv.gz") if in_range(f))
    tfiles = sorted(f for f in folder.glob("trades_*.csv.gz") if in_range(f))
    if not qfiles:
        raise FileNotFoundError(f"No quote files for {product} in {folder}")

    quotes = pd.concat((pd.read_csv(f) for f in qfiles), ignore_index=True)
    quotes["time"] = pd.to_datetime(quotes["exch_time"], utc=True, format="ISO8601").dt.tz_localize(None)
    quotes = quotes.sort_values(["time"], kind="stable")
    quotes = quotes[quotes["bid_px"] < quotes["ask_px"]]
    quotes = quotes[["time", "bid_px", "bid_sz", "ask_px", "ask_sz", "segment"]].reset_index(drop=True)

    if tfiles:
        trades = pd.concat((pd.read_csv(f) for f in tfiles), ignore_index=True)
        trades = trades.drop_duplicates("trade_id")
        trades["time"] = pd.to_datetime(trades["exch_time"], utc=True, format="ISO8601").dt.tz_localize(None)
        trades = trades.sort_values("time")[["time", "size", "sign"]].reset_index(drop=True)
    else:
        trades = pd.DataFrame(columns=["time", "size", "sign"])
    return quotes, trades
