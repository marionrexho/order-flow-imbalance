"""Run the recorder against a fake Coinbase server on this machine."""

import asyncio
import json
import sys
from pathlib import Path

import pandas as pd
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from record_coinbase import Recorder  # noqa: E402

MESSAGES = [
    {"type": "snapshot", "product_id": "BTC-USD",
     "bids": [["100.00", "1.0"], ["99.99", "2.0"]], "asks": [["100.01", "0.5"]]},
    {"type": "last_match", "product_id": "BTC-USD", "trade_id": 10, "side": "buy",
     "price": "100.00", "size": "0.1", "time": "2027-01-05T00:00:00.000Z"},
    {"type": "l2update", "product_id": "BTC-USD", "time": "2027-01-05T00:00:01.000Z",
     "changes": [["buy", "100.00", "1.5"]]},                          # top changes
    {"type": "l2update", "product_id": "BTC-USD", "time": "2027-01-05T00:00:02.000Z",
     "changes": [["buy", "99.98", "4"]]},                             # deeper level: no row
    {"type": "match", "product_id": "BTC-USD", "trade_id": 11, "side": "sell",
     "price": "100.01", "size": "0.2", "time": "2027-01-05T00:00:03.000Z"},
    {"type": "match", "product_id": "BTC-USD", "trade_id": 13, "side": "buy",
     "price": "100.00", "size": "0.3", "time": "2027-01-05T00:00:04.000Z"},  # trade 12 missed
]


async def fake_coinbase(ws):
    sub = json.loads(await ws.recv())
    assert sub["type"] == "subscribe" and "level2_batch" in sub["channels"]
    for m in MESSAGES:
        await ws.send(json.dumps(m))
    for _ in range(100):  # the real feed sends a heartbeat every second
        await asyncio.sleep(0.05)
        await ws.send(json.dumps({"type": "heartbeat", "product_id": "BTC-USD"}))


async def run_recorder(tmp_path, seconds, **kwargs):
    async with websockets.serve(fake_coinbase, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        rec = Recorder(["BTC-USD"], tmp_path, url=f"ws://127.0.0.1:{port}", **kwargs)
        task = asyncio.create_task(rec.run())
        await asyncio.sleep(seconds)
        rec.stopping = True
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        rec.close()
        return rec


def test_recorder_end_to_end(tmp_path):
    rec = asyncio.run(run_recorder(tmp_path, 1.0))
    q = pd.concat(pd.read_csv(f) for f in (tmp_path / "BTC-USD").glob("quotes_*.csv.gz"))
    t = pd.concat(pd.read_csv(f) for f in (tmp_path / "BTC-USD").glob("trades_*.csv.gz"))

    assert q["bid_sz"].tolist() == [1.0, 1.5]          # snapshot row + one real change
    assert t["sign"].tolist() == [1, -1]               # maker sell -> buyer aggressive (+1)
    assert rec.counts["missed_trades"] == 1


def test_scheduled_refresh_starts_a_new_segment(tmp_path):
    # Refresh every 0.5 s and run for 1.6 s: expect at least two connections.
    asyncio.run(run_recorder(tmp_path, 1.6, refresh_minutes=0.5 / 60))
    q = pd.concat(pd.read_csv(f) for f in (tmp_path / "BTC-USD").glob("quotes_*.csv.gz"))
    assert q["segment"].nunique() >= 2
