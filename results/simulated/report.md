# OFI replication: simulated

10s intervals, 30min regression windows, 65 windows in total.

## Compared with Cont, Kukanov & Stoikov (2014)

| Result | Paper (NYSE, Apr 2010) | This data |
|---|---|---|
| Average R² of price change on OFI | 65% | 23% (10th–90th pct: 15%–34%) |
| Average R² using trade imbalance only | 32% | 9% |
| Windows where OFI's slope is significant | 97% | 100% |
| Windows where trades stay significant next to OFI | 31% | 34% |
| R² after adding OFI² (does a curve help?) | 68% | 24% |
| Depth exponent λ in β = c / depth^λ | 0.98 | 0.85 |
| Constant c, with λ = 1 (theory: 0.5) | 0.45 | 0.38 |

## Depth law, per asset

| Asset | λ | std. error | λ = 1 rejected? | c | R² | windows |
|---|---|---|---|---|---|---|
| simulated | 0.85 | 0.10 | no | 0.38 | 0.39 | 65 |

## Extension: does OFI predict the next interval?

Target: next interval's price change. Predictors: depth-normalized OFI now and in the
two intervals before. Fit on the first 70% of the data in time order, tested on the rest.
Out-of-sample R² is measured against predicting no change.

| Asset | Same-interval R² | Next-interval R², in sample | Out of sample | Direction right (when price moved) | t-stat, OFI now |
|---|---|---|---|---|---|
| simulated | 45% | 0.81% | 0.97% | 58% | 6.5 |

## Time of day

| Time | Price impact vs avg | Depth vs avg | Avg R² | Windows |
|---|---|---|---|---|
| 09:30 | 1.29 | 0.96 | 0.20 | 5 |
| 10:00 | 1.37 | 0.77 | 0.25 | 5 |
| 10:30 | 1.44 | 0.78 | 0.30 | 5 |
| 11:00 | 1.00 | 1.16 | 0.20 | 5 |
| 11:30 | 1.05 | 1.08 | 0.22 | 5 |
| 12:00 | 0.95 | 0.85 | 0.24 | 5 |
| 12:30 | 0.88 | 0.87 | 0.23 | 5 |
| 13:00 | 0.91 | 1.08 | 0.26 | 5 |
| 13:30 | 1.00 | 0.86 | 0.28 | 5 |
| 14:00 | 1.01 | 0.78 | 0.27 | 5 |
| 14:30 | 0.83 | 0.91 | 0.23 | 5 |
| 15:00 | 0.61 | 1.69 | 0.18 | 5 |
| 15:30 | 0.68 | 1.23 | 0.20 | 5 |

## Charts

![](1_price_vs_ofi.png)

![](2_r2_ofi_vs_trades.png)

![](3_depth_law.png)

![](4_time_of_day.png)
