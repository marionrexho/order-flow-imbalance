"""A synthetic order book with a known answer, used to check the pipeline.

This is the "stylized order book" from Section 2 of the paper:
  * D shares wait at every price level behind the best bid and best ask.
  * Limit orders, cancels and market orders only happen at the best quotes.
  * When the best bid queue is used up, the bid drops one tick and the next
    queue (D shares) becomes the best. Same on the ask side, going up.
  * When the spread is wider than one tick, a new order can improve the price.

Under these rules the paper derives  mid-price change ~= OFI / (2 D)  (in ticks),
so if our OFI code and regressions are right, the fitted slope should come out
close to c / D with c near 1/2, and the depth exponent close to 1.

D is allowed to change through the day (thin near the open, thick at midday),
which is what lets us test the depth law.

Expect the fitted depth exponent to come out somewhat below 1 here (about 0.7-0.9).
The regressions can only see the queue at the best price, which bounces around
D, and a noisy measure of the explanatory variable biases a slope toward zero
(errors-in-variables / attenuation bias). The constant c should still be near
0.4-0.5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def intraday_depth(minutes_since_open: float, base_depth: float) -> float:
    """Depth through the day: thin at the open (40% of base_depth), about 1.4x by the afternoon."""
    x = minutes_since_open / 390.0  # 390 minutes in a 9:30-16:00 session
    return base_depth * (0.4 + 1.6 * x - 0.6 * x * x)


def simulate_order_book(
    n_days: int = 3,
    events_per_second: float = 4.0,
    base_depth: float = 2000.0,
    mean_order_size: float = 200.0,
    p_remove: float = 0.52,
    p_market_given_remove: float = 0.4,
    p_improve: float = 0.6,
    tick: float = 0.01,
    start_price: float = 50.0,
    start_date: str = "2026-04-06",
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate quote updates and trades for n_days sessions (9:30-16:00).

    Returns (quotes, trades) in the format described in ofi.py.
    p_remove slightly above 0.5 keeps queues from growing forever, so prices
    keep moving in both directions.
    """
    rng = np.random.default_rng(seed)
    quote_rows: list[tuple] = []
    trade_rows: list[tuple] = []

    bid = int(round(start_price / tick))      # prices kept as whole ticks
    ask = bid + 1

    for day in range(n_days):
        session_open = pd.Timestamp(start_date) + pd.Timedelta(days=day) + pd.Timedelta(hours=9, minutes=30)
        t = 0.0
        session_seconds = 390 * 60
        depth = intraday_depth(0, base_depth)
        qb = qa = depth

        while True:
            t += rng.exponential(1.0 / events_per_second)
            if t >= session_seconds:
                break
            depth = intraday_depth(t / 60.0, base_depth)
            size = rng.exponential(mean_order_size)
            side_is_bid = rng.random() < 0.5
            ts = session_open + pd.Timedelta(seconds=t)

            if ask - bid > 1 and rng.random() < p_improve:
                # A price-improving limit order inside a wide spread.
                if side_is_bid:
                    bid += 1
                    qb = size
                else:
                    ask -= 1
                    qa = size
            elif rng.random() < p_remove:
                is_market = rng.random() < p_market_given_remove
                if side_is_bid:
                    # Market sell or cancel hitting the bid queue.
                    amount = size if is_market else min(size, qb)
                    if is_market:
                        trade_rows.append((ts, amount, -1))
                    while amount >= qb:          # queue used up: bid drops a tick
                        amount -= qb
                        bid -= 1
                        qb = depth
                    qb -= amount
                else:
                    amount = size if is_market else min(size, qa)
                    if is_market:
                        trade_rows.append((ts, amount, +1))
                    while amount >= qa:
                        amount -= qa
                        ask += 1
                        qa = depth
                    qa -= amount
            else:
                # Limit order joining the queue at the best price.
                if side_is_bid:
                    qb += size
                else:
                    qa += size

            quote_rows.append((ts, bid * tick, qb, ask * tick, qa))

    quotes = pd.DataFrame(quote_rows, columns=["time", "bid_px", "bid_sz", "ask_px", "ask_sz"])
    trades = pd.DataFrame(trade_rows, columns=["time", "size", "sign"])
    # Each session is its own segment: never compute OFI across overnight gaps.
    quotes["segment"] = quotes["time"].dt.normalize().factorize()[0]
    return quotes, trades
