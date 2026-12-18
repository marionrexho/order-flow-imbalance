"""Order flow imbalance (OFI), following Section 2 of Cont, Kukanov & Stoikov (2014).

Input format used everywhere in this project
--------------------------------------------
quotes : DataFrame, one row per change at the top of the book, sorted by time
    time    pandas Timestamp
    bid_px  best bid price          bid_sz  shares/coins waiting at the best bid
    ask_px  best ask price          ask_sz  shares/coins waiting at the best ask
    segment (optional) integer id of an unbroken stretch of data. When the
            recorder reconnects after a drop, the segment number goes up, and we
            never compare a quote with one from a different segment.

trades : DataFrame, one row per trade
    time    pandas Timestamp
    size    trade size
    sign    +1 if the buyer was the aggressor (bought at the ask),
            -1 if the seller was the aggressor (sold at the bid)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def order_flow_contributions(quotes: pd.DataFrame) -> np.ndarray:
    """Return e_n for every quote update (the paper's equation for e_n).

    Compare each quote with the one before it:

    Bid side (demand):
      bid price went up        -> +new bid size      (a better buy order arrived)
      bid price went down      -> -old bid size      (the best buy queue was used up or cancelled)
      bid price unchanged      -> +(new size - old size)

    Ask side (supply), signs flipped because more supply pushes the price down:
      ask price went down      -> -new ask size
      ask price went up        -> +old ask size
      ask price unchanged      -> -(new size - old size)

    The paper writes this compactly with indicator functions:
      e_n =  1{Pb_n >= Pb_n-1} qb_n - 1{Pb_n <= Pb_n-1} qb_n-1
           - 1{Pa_n <= Pa_n-1} qa_n + 1{Pa_n >= Pa_n-1} qa_n-1
    which is exactly the table above (when a price is unchanged, both terms fire).

    The first row, and the first row of every new segment, gets 0 because there
    is no earlier quote to compare with.
    """
    pb = quotes["bid_px"].to_numpy(dtype=float)
    qb = quotes["bid_sz"].to_numpy(dtype=float)
    pa = quotes["ask_px"].to_numpy(dtype=float)
    qa = quotes["ask_sz"].to_numpy(dtype=float)

    e = np.zeros(len(quotes))
    if len(quotes) < 2:
        return e

    pb0, pb1 = pb[:-1], pb[1:]
    qb0, qb1 = qb[:-1], qb[1:]
    pa0, pa1 = pa[:-1], pa[1:]
    qa0, qa1 = qa[:-1], qa[1:]

    e[1:] = (
        (pb1 >= pb0) * qb1
        - (pb1 <= pb0) * qb0
        - (pa1 <= pa0) * qa1
        + (pa1 >= pa0) * qa0
    )

    if "segment" in quotes.columns:
        seg = quotes["segment"].to_numpy()
        e[1:][seg[1:] != seg[:-1]] = 0.0
    return e


def interval_table(
    quotes: pd.DataFrame,
    trades: pd.DataFrame | None = None,
    freq: str = "10s",
    tick_size: float = 0.01,
    max_gap: str = "5min",
) -> pd.DataFrame:
    """Build the table the regressions run on: one row per fixed time interval.

    Each interval (t_k-1, t_k] gets:
      ofi        sum of e_n for quote updates inside the interval
      dp         change in the mid price over the interval, in ticks
      ti         trade imbalance: buyer-initiated size minus seller-initiated size
      depth_sum  sum over updates of (bid size + ask size) / 2, and
      n_events   number of quote updates, so window averages of depth are
                 weighted by events, as in the paper
      valid      False if the interval has no starting price, contains a
                 break in the data (a new segment), or falls in a stretch with no
                 updates for longer than max_gap (overnight, weekends, outages),
                 so it must be skipped

    The mid price at a boundary is the last mid observed at or before it, so
    dp never uses a quote from the future.
    """
    q = quotes.sort_values("time", kind="stable").reset_index(drop=True)
    e = order_flow_contributions(q)
    mid = (q["bid_px"].to_numpy(float) + q["ask_px"].to_numpy(float)) / 2.0
    half_depth = (q["bid_sz"].to_numpy(float) + q["ask_sz"].to_numpy(float)) / 2.0

    seg = q["segment"].to_numpy() if "segment" in q.columns else np.zeros(len(q), int)

    ev = pd.DataFrame(
        {"ofi": e, "mid": mid, "depth": half_depth, "seg": seg},
        index=pd.DatetimeIndex(q["time"]),
    )
    r = ev.resample(freq, label="right", closed="right")
    out = pd.DataFrame(
        {
            "ofi": r["ofi"].sum(),
            "depth_sum": r["depth"].sum(),
            "n_events": r["ofi"].count(),
            "mid_end": r["mid"].last(),
            "seg_first": r["seg"].first(),
            "seg_last": r["seg"].last(),
        }
    )
    # Time of the latest update at or before each interval's end, and of the
    # first update after the interval started. For an empty interval, the gap
    # between the two is the length of the quiet stretch it sits in.
    event_times = pd.Series(ev.index, index=ev.index)
    rt = event_times.resample(freq, label="right", closed="right")
    last_event = rt.last().ffill()
    next_event = rt.first().bfill()

    # Carry the last known mid and segment forward through empty intervals.
    out["mid_end"] = out["mid_end"].ffill()
    out["seg_end"] = out["seg_last"].ffill()
    mid_start = out["mid_end"].shift(1)
    seg_start = out["seg_end"].shift(1)
    out["dp"] = (out["mid_end"] - mid_start) / tick_size

    # Valid only if we know the starting price and the whole interval (and the
    # boundary before it) lies inside one unbroken segment.
    seg_first = out["seg_first"].fillna(out["seg_end"])
    has_events = out["n_events"] > 0
    quiet_gap = next_event - last_event.shift(1)
    quiet_too_long = ~has_events & ~(quiet_gap <= pd.Timedelta(max_gap))
    out["valid"] = (
        mid_start.notna()
        & (seg_start == seg_first)
        & (seg_first == out["seg_end"])
        & ~quiet_too_long
    )

    out["ti"] = 0.0
    if trades is not None and len(trades):
        t = trades.set_index(pd.DatetimeIndex(trades["time"]))
        signed = (t["size"] * t["sign"]).resample(freq, label="right", closed="right").sum()
        out["ti"] = signed.reindex(out.index).fillna(0.0)

    out.index.name = "time"
    return out[["ofi", "dp", "ti", "depth_sum", "n_events", "valid"]]
