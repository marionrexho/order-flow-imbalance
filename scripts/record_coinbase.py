"""Record Coinbase top-of-book quotes and trades to disk, for weeks at a time.

Usage (from the project folder):
    python scripts/record_coinbase.py                      # BTC-USD, ETH-USD, SOL-USD
    python scripts/record_coinbase.py --products BTC-USD   # just one
    python scripts/record_coinbase.py --out data/coinbase

What it does
------------
* Connects to Coinbase's public websocket (no account or API key needed).
* Subscribes to:
    level2_batch  the order book, sent in 50 ms batches
    matches       every trade
    heartbeat     a message every second, so we notice if the feed stalls
* Keeps a local copy of each order book and writes a row every time the best
  bid/ask price or size changes.
* Writes one gzip file per product per UTC day:
    data/coinbase/BTC-USD/quotes_2027-01-05.csv.gz
    data/coinbase/BTC-USD/trades_2027-01-05.csv.gz
* Reconnects automatically. Each connection gets a new "segment" number, and
  the analysis never computes OFI across two segments.
* Also reconnects on purpose every hour. The public level2_batch feed doesn't
  guarantee every message arrives, so a local book can slowly drift from the
  real one. A fresh snapshot each hour caps how long any drift can last, at the
  cost of a few seconds of data per hour.

Known limitation (say this in your write-up): level2_batch bundles updates into
50 ms batches, so several changes inside one batch are netted together. The
paper used every quote update. At 10-second intervals this matters little, but
it means our OFI sees slightly fewer, larger events than the true one.

Stop with Ctrl+C. Files are flushed every few seconds, so little is lost.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

import websockets

import _path  # noqa: F401  (lets this script import the ofi package)
from ofi.book import OrderBook

FEED_URL = "wss://ws-feed.exchange.coinbase.com"
QUOTE_HEADER = "recv_time,exch_time,bid_px,bid_sz,ask_px,ask_sz,segment\n"
TRADE_HEADER = "recv_time,exch_time,trade_id,price,size,sign,segment\n"
STALL_SECONDS = 30      # reconnect if nothing arrives for this long
REFRESH_MINUTES = 60    # reconnect on purpose this often to get a fresh snapshot
FLUSH_SECONDS = 5


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


class DailyWriter:
    """Appends CSV rows to a gzip file that rolls over at midnight UTC."""

    def __init__(self, folder: Path, kind: str, header: str) -> None:
        self.folder, self.kind, self.header = folder, kind, header
        self.day: str | None = None
        self.fh = None
        folder.mkdir(parents=True, exist_ok=True)

    def write(self, line: str) -> None:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if day != self.day:
            self.close()
            path = self.folder / f"{self.kind}_{day}.csv.gz"
            new_file = not path.exists()
            # Appending to gzip makes a multi-part gzip file; pandas reads it fine.
            self.fh = gzip.open(path, "at", compresslevel=5)
            if new_file:
                self.fh.write(self.header)
            self.day = day
        self.fh.write(line)

    def flush(self) -> None:
        if self.fh:
            self.fh.flush()

    def close(self) -> None:
        if self.fh:
            self.fh.close()
            self.fh = None


class Recorder:
    def __init__(self, products: list[str], out: Path, url: str = FEED_URL,
                 refresh_minutes: float = REFRESH_MINUTES) -> None:
        self.products = products
        self.url = url
        self.refresh_minutes = refresh_minutes
        self.books = {p: OrderBook() for p in products}
        self.last_top = {p: None for p in products}
        self.quote_w = {p: DailyWriter(out / p, "quotes", QUOTE_HEADER) for p in products}
        self.trade_w = {p: DailyWriter(out / p, "trades", TRADE_HEADER) for p in products}
        self.last_trade_id = {p: None for p in products}
        self.segment = 0
        self.counts = {"quotes": 0, "trades": 0, "missed_trades": 0, "reconnects": 0}
        self.stopping = False

    # -- message handlers ---------------------------------------------------
    def on_snapshot(self, msg: dict, recv: str) -> None:
        p = msg["product_id"]
        self.books[p].apply_snapshot(msg["bids"], msg["asks"])
        self.last_top[p] = None
        self.record_top(p, recv, recv)

    def on_l2update(self, msg: dict, recv: str) -> None:
        p = msg["product_id"]
        self.books[p].apply_changes(msg["changes"])
        self.record_top(p, recv, msg.get("time", recv))

    def record_top(self, p: str, recv: str, exch: str) -> None:
        top = self.books[p].top()
        if top is None or top == self.last_top[p]:
            return
        self.last_top[p] = top
        self.quote_w[p].write(
            f"{recv},{exch},{top.bid_px},{top.bid_sz},{top.ask_px},{top.ask_sz},{self.segment}\n"
        )
        self.counts["quotes"] += 1

    def on_match(self, msg: dict, recv: str) -> None:
        p = msg["product_id"]
        tid = int(msg["trade_id"])
        prev = self.last_trade_id[p]
        if prev is not None and tid > prev + 1:
            self.counts["missed_trades"] += tid - prev - 1
        self.last_trade_id[p] = tid
        # "side" is the MAKER's side. A buy maker means a seller hit the bid,
        # so the aggressor sold: sign -1.
        sign = -1 if msg["side"] == "buy" else 1
        self.trade_w[p].write(
            f"{recv},{msg['time']},{tid},{msg['price']},{msg['size']},{sign},{self.segment}\n"
        )
        self.counts["trades"] += 1

    # -- connection loop ----------------------------------------------------
    async def run(self) -> None:
        backoff = 1
        while not self.stopping:
            self.segment = int(time.time() * 1000)  # unique and increasing
            try:
                await self.session()
                backoff = 1
            except asyncio.CancelledError:
                break
            except Exception as exc:  # dropped connection, stall, bad message...
                if self.stopping:
                    break
                self.counts["reconnects"] += 1
                print(f"{utc_now_iso()}  connection lost ({type(exc).__name__}: {exc}); "
                      f"reconnecting in {backoff}s", flush=True)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
        self.close()

    async def session(self) -> None:
        async with websockets.connect(self.url, max_size=None, ping_interval=20) as ws:
            await ws.send(json.dumps({
                "type": "subscribe",
                "product_ids": self.products,
                "channels": ["level2_batch", "matches", "heartbeat"],
            }))
            print(f"{utc_now_iso()}  connected, segment {self.segment}", flush=True)
            connected_at = last_flush = last_report = time.monotonic()
            while not self.stopping:
                if time.monotonic() - connected_at > self.refresh_minutes * 60:
                    print(f"{utc_now_iso()}  scheduled refresh", flush=True)
                    return
                raw = await asyncio.wait_for(ws.recv(), timeout=STALL_SECONDS)
                recv = utc_now_iso()
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind == "l2update":
                    self.on_l2update(msg, recv)
                elif kind == "snapshot":
                    self.on_snapshot(msg, recv)
                elif kind == "match":
                    self.on_match(msg, recv)
                elif kind == "last_match":
                    self.last_trade_id[msg["product_id"]] = int(msg["trade_id"])
                elif kind == "error":
                    raise RuntimeError(f"Coinbase error: {msg}")

                now = time.monotonic()
                if now - last_flush > FLUSH_SECONDS:
                    for w in (*self.quote_w.values(), *self.trade_w.values()):
                        w.flush()
                    last_flush = now
                if now - last_report > 60:
                    print(f"{utc_now_iso()}  {self.counts}", flush=True)
                    last_report = now

    def close(self) -> None:
        for w in (*self.quote_w.values(), *self.trade_w.values()):
            w.close()
        print(f"{utc_now_iso()}  stopped. totals: {self.counts}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--products", nargs="+", default=["BTC-USD", "ETH-USD", "SOL-USD"])
    ap.add_argument("--out", default="data/coinbase")
    ap.add_argument("--refresh-minutes", type=float, default=REFRESH_MINUTES,
                    help="reconnect this often for a fresh order book snapshot (default 60)")
    ap.add_argument("--url", default=FEED_URL, help=argparse.SUPPRESS)  # for tests
    args = ap.parse_args()

    rec = Recorder(args.products, Path(args.out), args.url, args.refresh_minutes)
    loop = asyncio.new_event_loop()

    def stop(*_):
        rec.stopping = True
        for task in asyncio.all_tasks(loop):
            task.cancel()

    try:
        loop.add_signal_handler(signal.SIGINT, stop)
        loop.add_signal_handler(signal.SIGTERM, stop)
    except NotImplementedError:  # Windows: Ctrl+C raises KeyboardInterrupt instead
        pass
    try:
        loop.run_until_complete(rec.run())
    except (KeyboardInterrupt, asyncio.CancelledError):
        rec.stopping = True
        rec.close()


if __name__ == "__main__":
    main()
