"""The pipeline must recover the known answer from the simulated order book."""

import numpy as np
import pandas as pd
import pytest

from ofi import regression as R
from ofi.ofi import interval_table
from ofi.simulate import simulate_order_book


@pytest.fixture(scope="module")
def sim_windows():
    quotes, trades = simulate_order_book(n_days=4, base_depth=800, seed=1)
    table = interval_table(quotes, trades)
    return table, R.window_regressions(table)


def test_depth_law_matches_theory(sim_windows):
    _, win = sim_windows
    d = R.depth_law(win)
    # Impact falls roughly like 1 / depth. In the simulation lambda comes out a
    # little below 1 because the queue we can see at the best price is a noisy
    # stand-in for D, which biases the slope toward 0 (errors-in-variables).
    assert 0.5 < d["lambda"] < 1.3
    assert 0.3 < d["c"] < 0.6                            # theory says 1/2


def test_ofi_beats_trades_and_is_significant(sim_windows):
    _, win = sim_windows
    s = R.summarize(win)
    assert s["ofi_r2_mean"] > s["ti_r2_mean"]
    assert s["beta_significant"] > 0.9
    assert s["quad_r2_mean"] - s["ofi_r2_mean"] < 0.05   # the relation is close to linear


def synthetic_table(n, dp_next_from_ofi):
    rng = np.random.default_rng(0)
    idx = pd.date_range("2027-01-05", periods=n, freq="10s")
    ofi = rng.normal(0, 100, n)
    depth = np.full(n, 50.0)
    dp = rng.normal(0, 1, n)
    if dp_next_from_ofi:
        dp[1:] = 2 * ofi[:-1] / depth[:-1]          # next move fully set by OFI now
    return pd.DataFrame({"ofi": ofi, "dp": dp, "ti": 0.0, "depth_sum": depth,
                         "n_events": 1, "valid": True}, index=idx)


def test_predictive_test_finds_a_real_signal():
    p = R.predictive_test(synthetic_table(3000, dp_next_from_ofi=True))
    assert p["oos_r2_vs_zero"] > 0.99


def test_predictive_test_finds_nothing_in_noise():
    p = R.predictive_test(synthetic_table(3000, dp_next_from_ofi=False))
    assert p["oos_r2_vs_zero"] < 0.01


def test_predictive_test_uses_time_order_split():
    p = R.predictive_test(synthetic_table(1000, dp_next_from_ofi=False), train_frac=0.7)
    assert p["n_train"] > p["n_test"]
    assert p["n_train"] + p["n_test"] <= 1000
