"""Put several runs side by side with the paper, e.g. NASDAQ stocks vs crypto.

    python scripts/compare_results.py results/lobster results/coinbase_BTC-USD_ETH-USD_SOL-USD

Writes results/comparison.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import _path  # noqa: F401
from ofi.regression import PAPER

ROWS = [
    ("Average R² on OFI", "ofi_r2_mean", "pct"),
    ("Average R² on trade imbalance", "ti_r2_mean", "pct"),
    ("OFI slope significant (share of windows)", "beta_significant", "pct"),
    ("Trades still significant next to OFI", "ti_significant_joint", "pct"),
    ("R² with OFI² added", "quad_r2_mean", "pct"),
    ("Depth exponent λ", "depth_lambda", "num"),
    ("Constant c", "depth_c", "num"),
    ("Half-hour windows", "n_windows", "int"),
]


def fmt(v, kind):
    if v is None or v != v:  # missing or NaN
        return "n/a"
    if kind == "pct":
        return f"{v:.0%}"
    if kind == "num":
        return f"{v:.2f}"
    return f"{int(v):,}"


def main(folders: list[str]) -> None:
    runs = [json.loads((Path(f) / "summary.json").read_text()) for f in folders]
    head = "| Result | Paper (NYSE 2010) | " + " | ".join(r["name"] for r in runs) + " |"
    lines = ["# Comparison", "", head, "|" + "---|" * (len(runs) + 2)]
    for label, key, kind in ROWS:
        paper = fmt(PAPER.get(key), kind) if key in PAPER else "273 per stock"
        lines.append(f"| {label} | {paper} | " + " | ".join(fmt(r["summary"].get(key), kind) for r in runs) + " |")
    out = Path("results/comparison.md")
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
