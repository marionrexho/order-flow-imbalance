"""The paper's regressions (Section 3) plus a predictive extension.

All functions take the output of ofi.interval_table (one row per 10-second
interval) and only use rows where valid is True.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

# Headline numbers from the paper, for side-by-side comparison.
PAPER = {
    "ofi_r2_mean": 0.65,         # average R^2 of price change on OFI (10s, per half hour)
    "ti_r2_mean": 0.32,          # same with trade imbalance instead of OFI
    "beta_significant": 0.97,    # share of windows where OFI's slope is significant
    "ti_significant_joint": 0.31,  # share where trade imbalance stays significant next to OFI
    "quad_r2_mean": 0.68,        # R^2 after adding an OFI^2 term
    "depth_lambda": 0.98,        # exponent in  beta = c / depth^lambda
    "depth_c": 0.45,             # constant c (theory says 1/2)
}


def _ols(y: np.ndarray, X: np.ndarray) -> sm.regression.linear_model.RegressionResults:
    return sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()


def window_regressions(
    table: pd.DataFrame, window: str = "30min", min_obs: int = 30
) -> pd.DataFrame:
    """Run the paper's regressions separately in every half-hour window.

    For each window i (about 180 ten-second intervals):
      (1) dp = a + beta * OFI                     -> beta, t-stat, R^2
      (2) dp = a + b * TI                         -> R^2 using trades only
      (3) dp = a + beta * OFI + b * TI            -> is TI still significant?
      (4) dp = a + beta * OFI + g * OFI^2         -> does a curve help?
    and the window's average depth AD_i (event-weighted, as in the paper).
    """
    v = table[table["valid"]]
    if len(v) < 2:
        return pd.DataFrame()
    # Rows are labeled by interval END, so shift back one interval before
    # grouping: the interval 9:59:50-10:00:00 belongs to the 9:30 window.
    step = pd.Series(table.index).diff().min()
    window_start = (v.index - step).floor(window)
    rows = []
    for start, w in v.groupby(window_start):
        if len(w) < min_obs or w["ofi"].std() == 0 or w["dp"].std() == 0:
            continue
        y = w["dp"].to_numpy()
        ofi = w["ofi"].to_numpy()
        ti = w["ti"].to_numpy()

        m1 = _ols(y, ofi)
        row = {
            "window_start": start,
            "n": len(w),
            "beta": m1.params[1],
            "beta_t": m1.tvalues[1],
            "r2_ofi": m1.rsquared,
            "avg_depth": w["depth_sum"].sum() / max(w["n_events"].sum(), 1),
        }
        if ti.std() > 0:
            row["r2_ti"] = _ols(y, ti).rsquared
            m3 = _ols(y, np.column_stack([ofi, ti]))
            row["ti_t_joint"] = m3.tvalues[2]
        else:
            row["r2_ti"] = np.nan
            row["ti_t_joint"] = np.nan
        row["r2_quad"] = _ols(y, np.column_stack([ofi, ofi**2])).rsquared
        rows.append(row)
    return pd.DataFrame(rows).set_index("window_start") if rows else pd.DataFrame()


def depth_law(win: pd.DataFrame) -> dict:
    """Fit beta_i = c / AD_i^lambda across windows (the paper's depth law).

    Step 1: log(beta) = log(c) - lambda * log(AD)  gives lambda.
    Step 2: with lambda set to 1 (the theory's value, which step 1 tests), a
            no-intercept fit of beta on 1/AD gives c, and its R^2 says how well
            depth explains the price impact. Fixing lambda = 1 keeps c in the
            same units as the theory (c = 1/2), so it can be compared across
            assets and with the paper's average of 0.45.
    """
    w = win[(win["beta"] > 0) & (win["avg_depth"] > 0)]
    if len(w) < 5:
        return {}
    loglog = _ols(np.log(w["beta"].to_numpy()), np.log(w["avg_depth"].to_numpy()))
    lam = -loglog.params[1]
    x = 1.0 / w["avg_depth"].to_numpy()
    lin = sm.OLS(w["beta"].to_numpy(), x).fit()
    resid = w["beta"].to_numpy() - lin.params[0] * x
    r2 = 1 - (resid**2).sum() / ((w["beta"] - w["beta"].mean()) ** 2).sum()
    lam_se = loglog.bse[1]
    return {
        "lambda": lam,
        "lambda_se": lam_se,
        "lambda_1_rejected": abs(lam - 1) / lam_se > 1.96,
        "c": lin.params[0],
        "r2": r2,
        "n_windows": len(w),
    }


def intraday_profile(win: pd.DataFrame, by: str = "halfhour") -> pd.DataFrame:
    """Average beta, depth and R^2 by time of day.

    by="halfhour" groups 9:30, 10:00, ... (stocks); by="hour" groups 0..23 (crypto, UTC).
    """
    idx = win.index
    key = idx.strftime("%H:%M") if by == "halfhour" else idx.hour
    g = win.groupby(key)
    prof = g[["beta", "avg_depth", "r2_ofi"]].mean()
    prof["beta_rel"] = prof["beta"] / win["beta"].mean()
    prof["depth_rel"] = prof["avg_depth"] / win["avg_depth"].mean()
    prof["n_windows"] = g.size()
    return prof


def summarize(win: pd.DataFrame) -> dict:
    """Headline numbers to compare with the paper."""
    return {
        "n_windows": len(win),
        "ofi_r2_mean": win["r2_ofi"].mean(),
        "ofi_r2_p10": win["r2_ofi"].quantile(0.10),
        "ofi_r2_p90": win["r2_ofi"].quantile(0.90),
        "ti_r2_mean": win["r2_ti"].mean(),
        "beta_t_mean": win["beta_t"].mean(),
        "beta_significant": (win["beta_t"].abs() > 1.96).mean(),
        "ti_significant_joint": (win["ti_t_joint"].dropna().abs() > 1.96).mean()
        if win["ti_t_joint"].notna().any() else float("nan"),
        "quad_r2_mean": win["r2_quad"].mean(),
    }


def predictive_test(table: pd.DataFrame, train_frac: float = 0.7, n_lags: int = 3) -> dict:
    """Extension beyond the paper: does OFI predict the NEXT interval's move?

    The paper's relation is same-interval. Here the target is dp at k+1 and the
    predictors are depth-normalized OFI at k, k-1, ... (all known at time k).
    OFI is divided by the interval's average depth because the paper shows the
    impact of one share scales with 1/depth.

    The data is split by time, never shuffled: fit on the first train_frac,
    evaluate on the rest. Out-of-sample R^2 is measured against a forecast of
    zero (no move), which is the honest baseline for price changes.
    """
    t = table.copy()
    depth = (t["depth_sum"] / t["n_events"].where(t["n_events"] > 0)).ffill()
    t["nofi"] = t["ofi"] / depth

    cols = [f"nofi_lag{j}" for j in range(n_lags)]
    for j in range(n_lags):
        t[f"nofi_lag{j}"] = t["nofi"].shift(j)
    t["target"] = t["dp"].shift(-1)

    # Every interval used, from k-(n_lags-1) to k+1, must be valid.
    ok = t["valid"].astype(bool)
    for j in range(n_lags):
        ok &= t["valid"].shift(j, fill_value=False).astype(bool)
    ok &= t["valid"].shift(-1, fill_value=False).astype(bool)
    d = t[ok].dropna(subset=cols + ["target"])

    split = int(len(d) * train_frac)
    train, test = d.iloc[:split], d.iloc[split:]

    model = sm.OLS(train["target"], sm.add_constant(train[cols])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 6}
    )
    pred = model.predict(sm.add_constant(test[cols], has_constant="add"))
    y = test["target"].to_numpy()
    oos_r2 = 1 - ((y - pred) ** 2).sum() / (y**2).sum()

    moved = y != 0
    hit_rate = (np.sign(pred[moved]) == np.sign(y[moved])).mean() if moved.any() else np.nan

    # Same-interval relation on the same rows, for reference.
    same = sm.OLS(d["dp"], sm.add_constant(d["nofi_lag0"])).fit()

    return {
        "n_train": len(train),
        "n_test": len(test),
        "coef": model.params.to_dict(),
        "hac_t": model.tvalues.to_dict(),
        "in_sample_r2": model.rsquared,
        "oos_r2_vs_zero": oos_r2,
        "direction_hit_rate": hit_rate,
        "share_test_moves": moved.mean(),
        "same_interval_r2": same.rsquared,
    }
