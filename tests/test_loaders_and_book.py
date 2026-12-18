"""Loaders and the local order book, without any network access."""

import gzip

import pandas as pd
import pytest

from ofi.book import OrderBook, Top
from ofi.loaders import find_lobster_pairs, load_coinbase, load_lobster


def test_lobster_loader(tmp_path):
    # time, type, id, size, price(x10000), direction
    msg = [
        "34200.10,1,1,100,1000000,1",   # new buy limit order at $100.00
        "34200.20,1,2,50,1000100,-1",   # new sell limit order at $100.01
        "34200.30,4,1,30,1000000,1",    # buy order executed -> a seller was aggressive
        "34200.40,4,2,10,1000100,-1",   # sell order executed -> a buyer was aggressive
    ]
    book = [  # ask px, ask size, bid px, bid size
        "9999999999,0,1000000,100",     # no ask yet: must be dropped
        "1000100,50,1000000,100",
        "1000100,50,1000000,70",
        "1000100,40,1000000,70",
    ]
    m = tmp_path / "TEST_2012-06-21_34200000_57600000_message_1.csv"
    ob = tmp_path / "TEST_2012-06-21_34200000_57600000_orderbook_1.csv"
    m.write_text("\n".join(msg) + "\n")
    ob.write_text("\n".join(book) + "\n")

    assert find_lobster_pairs(tmp_path) == [(m, ob)]
    quotes, trades = load_lobster(m, ob)

    assert len(quotes) == 3
    assert quotes.iloc[0][["bid_px", "ask_px"]].tolist() == [100.00, 100.01]
    assert quotes.iloc[0]["time"] == pd.Timestamp("2012-06-21 09:30:00.200")
    assert trades["sign"].tolist() == [-1, 1]
    assert trades["size"].tolist() == [30, 10]


def test_order_book_tracks_best_levels():
    b = OrderBook()
    b.apply_snapshot(bids=[["100.00", "1.0"], ["99.99", "2.0"]],
                     asks=[["100.01", "0.5"], ["100.02", "3.0"]])
    assert b.top() == Top(100.00, 1.0, 100.01, 0.5)

    b.apply_changes([["sell", "100.01", "0"]])            # best ask level removed
    assert b.top() == Top(100.00, 1.0, 100.02, 3.0)

    b.apply_changes([["buy", "100.005", "0.7"]])           # new better bid
    assert b.top().bid_px == 100.005

    b.apply_changes([["buy", "100.03", "1"]])              # would cross the book
    assert b.top() is None


def test_coinbase_loader_reads_recorder_files(tmp_path):
    folder = tmp_path / "BTC-USD"
    folder.mkdir()
    with gzip.open(folder / "quotes_2027-01-05.csv.gz", "wt") as f:
        f.write("recv_time,exch_time,bid_px,bid_sz,ask_px,ask_sz,segment\n")
        f.write("2027-01-05T00:00:00.1Z,2027-01-05T00:00:00.05Z,100,1,100.01,2,7\n")
        f.write("2027-01-05T00:00:00.2Z,2027-01-05T00:00:00.15Z,100,1.5,100.01,2,7\n")
    # A second gzip member appended later (what happens after a restart).
    with gzip.open(folder / "quotes_2027-01-05.csv.gz", "at") as f:
        f.write("2027-01-05T00:00:09.2Z,2027-01-05T00:00:09.15Z,100.5,1,100.51,2,8\n")
    with gzip.open(folder / "trades_2027-01-05.csv.gz", "wt") as f:
        f.write("recv_time,exch_time,trade_id,price,size,sign,segment\n")
        f.write("2027-01-05T00:00:00.3Z,2027-01-05T00:00:00.25Z,11,100.01,0.1,1,7\n")
        f.write("2027-01-05T00:00:00.3Z,2027-01-05T00:00:00.25Z,11,100.01,0.1,1,7\n")  # duplicate

    quotes, trades = load_coinbase(tmp_path, "BTC-USD")
    assert len(quotes) == 3
    assert quotes["segment"].tolist() == [7, 7, 8]
    assert len(trades) == 1
    with pytest.raises(FileNotFoundError):
        load_coinbase(tmp_path, "ETH-USD")
