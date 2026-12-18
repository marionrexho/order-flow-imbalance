"""OFI must match the paper's definition case by case."""

import numpy as np
import pandas as pd
import pytest

from ofi.ofi import interval_table, order_flow_contributions


def two_quotes(before, after):
    cols = ["bid_px", "bid_sz", "ask_px", "ask_sz"]
    return pd.DataFrame([before, after], columns=cols)


# (before, after, expected e_n) for each case in the paper's definition.
CASES = [
    # bid side, ask unchanged
    ((10.00, 100, 10.01, 50), (10.00, 130, 10.01, 50), +30),   # more buyers at the bid
    ((10.00, 100, 10.01, 50), (10.00, 60, 10.01, 50), -40),    # buyers cancelled / sold into
    ((10.00, 100, 10.02, 50), (10.01, 70, 10.02, 50), +70),    # better bid arrived: +new size
    ((10.00, 100, 10.01, 50), (9.99, 300, 10.01, 50), -100),   # bid queue gone: -old size
    # ask side, bid unchanged
    ((10.00, 100, 10.01, 50), (10.00, 100, 10.01, 80), -30),   # more sellers at the ask
    ((10.00, 100, 10.01, 50), (10.00, 100, 10.01, 20), +30),   # sellers cancelled / bought from
    ((10.00, 100, 10.02, 50), (10.00, 100, 10.01, 40), -40),   # better ask arrived: -new size
    ((10.00, 100, 10.01, 50), (10.00, 100, 10.02, 500), +50),  # ask queue gone: +old size
    # both sides at once
    ((10.00, 100, 10.01, 50), (10.00, 120, 10.01, 30), +40),
]


@pytest.mark.parametrize("before,after,expected", CASES)
def test_each_case_of_the_definition(before, after, expected):
    e = order_flow_contributions(two_quotes(before, after))
    assert e[0] == 0
    assert e[1] == pytest.approx(expected)


def test_no_ofi_across_a_data_break():
    q = two_quotes((10.00, 100, 10.01, 50), (10.00, 900, 10.01, 50))
    q["segment"] = [0, 1]
    assert order_flow_contributions(q)[1] == 0


def make_quotes(rows, start="2027-01-05 10:00:00"):
    t0 = pd.Timestamp(start)
    return pd.DataFrame(
        [(t0 + pd.Timedelta(seconds=s), *r) for s, *r in rows],
        columns=["time", "bid_px", "bid_sz", "ask_px", "ask_sz"],
    )


def test_interval_table_sums_ofi_and_measures_mid_change_in_ticks():
    q = make_quotes([
        (0.0, 10.00, 100, 10.02, 100),
        (5.0, 10.00, 150, 10.02, 100),    # +50, still in (0, 10]
        (12.0, 10.01, 40, 10.02, 100),    # bid up: +40, in (10, 20]; mid +0.5 tick
        (15.0, 10.01, 40, 10.03, 70),     # ask up: +100 (old ask size); mid +0.5 tick
    ])
    trades = pd.DataFrame({"time": [q.time[1], q.time[2], q.time[3]], "size": [5, 7, 2], "sign": [1, -1, 1]})
    t = interval_table(q, trades, freq="10s", tick_size=0.01)

    second = t.loc[pd.Timestamp("2027-01-05 10:00:20")]
    assert second["ofi"] == pytest.approx(140)
    assert second["dp"] == pytest.approx(1.0)        # mid 10.01 -> 10.02
    assert second["ti"] == pytest.approx(-7 + 2)
    assert second["n_events"] == 2
    assert bool(second["valid"])


def test_interval_spanning_a_break_is_invalid():
    q = make_quotes([(0, 10.00, 100, 10.01, 100), (5, 10.00, 120, 10.01, 100),
                     (15, 10.05, 100, 10.06, 100), (25, 10.05, 90, 10.06, 100)])
    q["segment"] = [0, 0, 1, 1]
    t = interval_table(q, freq="10s")
    assert not t.loc[pd.Timestamp("2027-01-05 10:00:20"), "valid"]   # contains the break
    assert t.loc[pd.Timestamp("2027-01-05 10:00:30"), "valid"]       # fully after it


def test_long_quiet_stretch_is_invalid_but_short_one_is_fine():
    q = make_quotes([(0, 10.00, 100, 10.01, 100), (5, 10.00, 110, 10.01, 100),
                     (25, 10.00, 120, 10.01, 100),               # 20 s pause: fine
                     (25 + 3600, 10.00, 130, 10.01, 100)])       # 1 hour pause: not fine
    t = interval_table(q, freq="10s", max_gap="5min")
    assert t.loc[pd.Timestamp("2027-01-05 10:00:20"), "valid"]       # empty but short pause
    assert not t.loc[pd.Timestamp("2027-01-05 10:30:00"), "valid"]   # inside the hour gap
