"""A local copy of one exchange order book, rebuilt from Coinbase level2 messages.

Coinbase sends one "snapshot" (the whole book) and then "l2update" messages.
Each change is [side, price, size], where size is the NEW total at that price
("0" means the level is gone). We only need the best bid and ask, but we must
track every level so that when the best level empties we know the next one.
"""

from __future__ import annotations

from typing import Iterable, NamedTuple

from sortedcontainers import SortedDict


class Top(NamedTuple):
    bid_px: float
    bid_sz: float
    ask_px: float
    ask_sz: float


class OrderBook:
    def __init__(self) -> None:
        self.bids: SortedDict = SortedDict()  # price -> size, highest price is best
        self.asks: SortedDict = SortedDict()  # price -> size, lowest price is best

    def apply_snapshot(self, bids: Iterable, asks: Iterable) -> None:
        self.bids = SortedDict({float(p): float(s) for p, s in bids if float(s) > 0})
        self.asks = SortedDict({float(p): float(s) for p, s in asks if float(s) > 0})

    def apply_changes(self, changes: Iterable) -> None:
        for side, price, size in changes:
            book = self.bids if side == "buy" else self.asks
            p, s = float(price), float(size)
            if s == 0:
                book.pop(p, None)
            else:
                book[p] = s

    def top(self) -> Top | None:
        """Best bid and ask, or None if either side is empty or the book is crossed."""
        if not self.bids or not self.asks:
            return None
        bid_px, bid_sz = self.bids.peekitem(-1)
        ask_px, ask_sz = self.asks.peekitem(0)
        if bid_px >= ask_px:
            return None
        return Top(bid_px, bid_sz, ask_px, ask_sz)
