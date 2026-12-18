"""Run the full replication on one dataset and write a report with charts.

Examples (from the project folder):
    python scripts/run_analysis.py sim                              # simulated book, no data needed
    python scripts/run_analysis.py lobster --folder data/lobster    # NASDAQ sample files
    python scripts/run_analysis.py coinbase --product BTC-USD       # your recorded data
    python scripts/run_analysis.py coinbase --product ETH-USD --start 2027-01-05 --end 2027-01-25

Output goes to results/<name>/:
    report.md      the numbers next to the paper's
    summary.json   the same numbers, for compare_results.py
    windows.csv    one row per half-hour regression
    *.png          charts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _path  # noqa: F401
from ofi import regression as R
from ofi.loaders import find_lobster_pairs, load_coinbase, load_lobster
from ofi.ofi import interval_table
from ofi.simulate import simulate_order_book


def analyze(name: str, datasets: list[tuple[str, pd.DataFrame, pd.DataFrame]], args, out: Path,
            intraday_by: str) -> dict:
    """datasets: list of (label, quotes, trades), e.g. one per stock."""
    out.mkdir(parents=True, exist_ok=True)
    all_windows, tables, depth_fits, preds = [], [], {}, {}

    for label, quotes, trades in datasets:
        table = interval_table(quotes, trades, freq=args.interval, tick_size=args.tick)
        win = R.window_regressions(table, window=args.window, min_obs=args.min_obs)
        if win.empty:
            print(f"  {label}: not enough data for any window, skipped")
            continue
        win["asset"] = label
        all_windows.append(win)
        tables.append((label, table, win))
        depth_fits[label] = R.depth_law(win)
        try:
            preds[label] = R.predictive_test(table)
        except Exception as exc:  # too little data for a split, etc.
            preds[label] = {"error": str(exc)}
        print(f"  {label}: {len(quotes):,} quote updates, {len(trades):,} trades, {len(win)} windows")

    if not all_windows:
        raise SystemExit("No usable data.")
    windows = pd.concat(all_windows)
    windows.to_csv(out / "windows.csv")

    summary = R.summarize(windows)
    lambdas = [d["lambda"] for d in depth_fits.values() if d]
    cs = [d["c"] for d in depth_fits.values() if d]
    summary["depth_lambda"] = float(np.mean(lambdas)) if lambdas else np.nan
    summary["depth_c"] = float(np.mean(cs)) if cs else np.nan
    summary = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in summary.items()}

    profile = R.intraday_profile(windows, by=intraday_by)
    make_charts(tables, windows, profile, out, name)
    write_report(name, summary, depth_fits, preds, profile, out, args)

    (out / "summary.json").write_text(json.dumps(
        {"name": name, "summary": summary, "depth_law": depth_fits, "predictive": preds},
        indent=2, default=float))
    print(f"\nWrote {out}/report.md")
    return summary


# ------------------------------------------------------------------ charts
def make_charts(tables, windows, profile, out: Path, name: str) -> None:
    # 1. Price change vs OFI in the window with the median R^2 (a typical one).
    label, table, win = tables[0]
    w0 = win["r2_ofi"].sub(win["r2_ofi"].median()).abs().idxmin()
    seg = table[table["valid"]].loc[w0: w0 + pd.Timedelta("30min")]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(seg["ofi"], seg["dp"], s=10, alpha=0.5)
    b, a = np.polyfit(seg["ofi"], seg["dp"], 1)
    xs = np.linspace(seg["ofi"].min(), seg["ofi"].max(), 50)
    ax.plot(xs, a + b * xs, color="C3", lw=2, label=f"slope {b:.2e}, R² {win.loc[w0, 'r2_ofi']:.2f}")
    ax.set(xlabel="Order flow imbalance in the interval", ylabel="Mid-price change (ticks)",
           title=f"{label}: one typical half hour ({w0:%Y-%m-%d %H:%M})")
    ax.axhline(0, color="grey", lw=0.5); ax.axvline(0, color="grey", lw=0.5); ax.legend()
    fig.tight_layout(); fig.savefig(out / "1_price_vs_ofi.png", dpi=150); plt.close(fig)

    # 2. R^2: order flow imbalance vs trade imbalance.
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bins = np.linspace(0, 1, 26)
    ax.hist(windows["r2_ofi"].dropna(), bins=bins, alpha=0.7, label="Order flow imbalance")
    ax.hist(windows["r2_ti"].dropna(), bins=bins, alpha=0.7, label="Trade imbalance")
    ax.axvline(R.PAPER["ofi_r2_mean"], color="C0", ls="--", lw=1, label="Paper OFI average (0.65)")
    ax.axvline(R.PAPER["ti_r2_mean"], color="C1", ls="--", lw=1, label="Paper trades average (0.32)")
    ax.set(xlabel="R² per half-hour regression", ylabel="Number of windows",
           title=f"{name}: how much of the price move each explains")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "2_r2_ofi_vs_trades.png", dpi=150); plt.close(fig)

    # 3. Depth law: price impact vs depth, log-log.
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for lab, g in windows[windows["beta"] > 0].groupby("asset"):
        ax.scatter(g["avg_depth"], g["beta"], s=12, alpha=0.6, label=lab)
    d = windows[windows["beta"] > 0]
    xs = np.geomspace(d["avg_depth"].min(), d["avg_depth"].max(), 50)
    ax.plot(xs, 0.5 / xs, color="k", ls="--", lw=1, label="Theory: 1 / (2 × depth)")
    ax.set(xscale="log", yscale="log", xlabel="Average depth at best quotes",
           ylabel="Price impact β (ticks per unit OFI)", title=f"{name}: deeper book, smaller impact")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "3_depth_law.png", dpi=150); plt.close(fig)

    # 4. Time of day.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(profile))
    ax.plot(x, profile["beta_rel"], marker="o", label="Price impact (vs average)")
    ax.plot(x, profile["depth_rel"], marker="s", label="Depth (vs average)")
    ax.axhline(1, color="grey", lw=0.5)
    ax.set_xticks(x, [str(i) for i in profile.index], rotation=45, fontsize=8)
    ax.set(ylabel="Relative to daily average", title=f"{name}: time-of-day pattern")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "4_time_of_day.png", dpi=150); plt.close(fig)


# ------------------------------------------------------------------ report
def write_report(name, s, depth_fits, preds, profile, out: Path, args) -> None:
    P = R.PAPER
    pct = lambda v: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.0%}"
    num = lambda v, f=".2f": "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, f)
    lines = [
        f"# OFI replication: {name}",
        "",
        f"{args.interval} intervals, {args.window} regression windows, {s['n_windows']} windows in total.",
        "",
        "## Compared with Cont, Kukanov & Stoikov (2014)",
        "",
        "| Result | Paper (NYSE, Apr 2010) | This data |",
        "|---|---|---|",
        f"| Average R² of price change on OFI | {pct(P['ofi_r2_mean'])} | {pct(s['ofi_r2_mean'])} "
        f"(10th–90th pct: {pct(s['ofi_r2_p10'])}–{pct(s['ofi_r2_p90'])}) |",
        f"| Average R² using trade imbalance only | {pct(P['ti_r2_mean'])} | {pct(s['ti_r2_mean'])} |",
        f"| Windows where OFI's slope is significant | {pct(P['beta_significant'])} | {pct(s['beta_significant'])} |",
        f"| Windows where trades stay significant next to OFI | {pct(P['ti_significant_joint'])} | {pct(s['ti_significant_joint'])} |",
        f"| R² after adding OFI² (does a curve help?) | {pct(P['quad_r2_mean'])} | {pct(s['quad_r2_mean'])} |",
        f"| Depth exponent λ in β = c / depth^λ | {P['depth_lambda']} | {num(s['depth_lambda'])} |",
        f"| Constant c, with λ = 1 (theory: 0.5) | {P['depth_c']} | {num(s['depth_c'])} |",
        "",
        "## Depth law, per asset",
        "",
        "| Asset | λ | std. error | λ = 1 rejected? | c | R² | windows |",
        "|---|---|---|---|---|---|---|",
    ]
    for lab, d in depth_fits.items():
        if d:
            lines.append(f"| {lab} | {d['lambda']:.2f} | {d['lambda_se']:.2f} | "
                         f"{'yes' if d['lambda_1_rejected'] else 'no'} | {d['c']:.2f} | {d['r2']:.2f} | {d['n_windows']} |")
        else:
            lines.append(f"| {lab} | too few windows | | | | | |")

    lines += [
        "",
        "## Extension: does OFI predict the next interval?",
        "",
        "Target: next interval's price change. Predictors: depth-normalized OFI now and in the",
        "two intervals before. Fit on the first 70% of the data in time order, tested on the rest.",
        "Out-of-sample R² is measured against predicting no change.",
        "",
        "| Asset | Same-interval R² | Next-interval R², in sample | Out of sample | Direction right (when price moved) | t-stat, OFI now |",
        "|---|---|---|---|---|---|",
    ]
    for lab, p in preds.items():
        if "error" in p:
            lines.append(f"| {lab} | {p['error']} | | | | |")
        else:
            lines.append(f"| {lab} | {pct(p['same_interval_r2'])} | {p['in_sample_r2']:.2%} | "
                         f"{p['oos_r2_vs_zero']:.2%} | {pct(p['direction_hit_rate'])} | "
                         f"{p['hac_t'].get('nofi_lag0', float('nan')):.1f} |")

    lines += [
        "",
        "## Time of day",
        "",
        "| Time | Price impact vs avg | Depth vs avg | Avg R² | Windows |",
        "|---|---|---|---|---|",
    ]
    for t, r in profile.iterrows():
        lines.append(f"| {t} | {r['beta_rel']:.2f} | {r['depth_rel']:.2f} | {r['r2_ofi']:.2f} | {int(r['n_windows'])} |")

    lines += [
        "",
        "## Charts",
        "",
        "![](1_price_vs_ofi.png)", "", "![](2_r2_ofi_vs_trades.png)", "",
        "![](3_depth_law.png)", "", "![](4_time_of_day.png)", "",
    ]
    (out / "report.md").write_text("\n".join(lines))


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["sim", "lobster", "coinbase"])
    ap.add_argument("--folder", default="data/lobster", help="LOBSTER folder")
    ap.add_argument("--data", default="data/coinbase", help="Coinbase data folder")
    ap.add_argument("--product", nargs="+", default=["BTC-USD"], help="Coinbase product(s)")
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--interval", default="10s", help="interval length (paper: 10s)")
    ap.add_argument("--window", default="30min", help="regression window (paper: 30min)")
    ap.add_argument("--min-obs", type=int, default=30)
    ap.add_argument("--tick", type=float, default=0.01, help="tick size in dollars")
    ap.add_argument("--days", type=int, default=5, help="days to simulate (sim only)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    if args.source == "sim":
        quotes, trades = simulate_order_book(n_days=args.days, base_depth=800)
        datasets, name, by = [("simulated", quotes, trades)], "simulated", "halfhour"
    elif args.source == "lobster":
        pairs = find_lobster_pairs(args.folder)
        if not pairs:
            raise SystemExit(f"No LOBSTER file pairs found in {args.folder}. See README.")
        datasets = []
        for m, ob in pairs:
            q, t = load_lobster(m, ob)
            datasets.append((m.name.split("_")[0], q, t))
        name, by = "lobster", "halfhour"
    else:
        datasets = []
        for prod in args.product:
            q, t = load_coinbase(args.data, prod, args.start, args.end)
            datasets.append((prod, q, t))
        name, by = "coinbase_" + "_".join(args.product), "hour"

    print(f"Analyzing {name}...")
    analyze(name, datasets, args, Path(args.out) / name, by)


if __name__ == "__main__":
    main()
