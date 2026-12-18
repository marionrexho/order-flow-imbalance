# Order Flow Imbalance: replicating Cont, Kukanov & Stoikov on stocks and crypto

This project replicates **"The Price Impact of Order Book Events"** by Rama Cont, Arseniy Kukanov
(Columbia) and Sasha Stoikov (Cornell), *Journal of Financial Econometrics*, 2014
([free on arXiv](https://arxiv.org/abs/1011.6402)), and asks two new questions:

1. **Does the result still hold in a different market, 15+ years later?** The paper used NYSE stocks
   in April 2010. This project tests NASDAQ stocks (LOBSTER sample data) and crypto (BTC, ETH, SOL
   on Coinbase), recorded live.
2. **Does order flow predict the *next* price move?** The paper shows a same-interval relation. This
   project tests whether recent order flow forecasts the following 10 seconds, out of sample.

## The idea in one paragraph

At any moment there's a queue of buyers at the best bid and a queue of sellers at the best ask.
**Order flow imbalance (OFI)** adds up how those two queues change: buyers joining or improving
their price counts as +, buyers leaving counts as −, and the reverse for sellers. The paper finds
that over 10-second intervals, OFI explains about 65% of mid-price changes with a simple straight
line. It also finds that the slope shrinks in proportion to 1/depth (a deeper book absorbs pressure
better), and that once you know OFI, trades add almost nothing.

## Project layout

```
ofi/
  ofi.py          OFI (the paper's e_n definition) and the 10-second interval table
  regression.py   per-half-hour regressions, depth law, time of day, predictive test
  simulate.py     a synthetic order book with a known answer, used to test everything
  loaders.py      LOBSTER sample files and recorded Coinbase files -> one common format
  book.py         local copy of a Coinbase order book, rebuilt from level2 messages
scripts/
  record_coinbase.py   records Coinbase quotes and trades to disk, for weeks
  run_analysis.py      runs the full replication on one dataset, writes a report and charts
  compare_results.py   puts several runs side by side with the paper
tests/                 23 tests, including a fake Coinbase server for the recorder
```

## Setup

You need Python 3.10 or newer.

```bash
cd ofi-replication
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                             # should print "23 passed"
```

## Step 1: check the pipeline on simulated data (no downloads)

```bash
python scripts/run_analysis.py sim
```

This builds the paper's "stylized order book", where the right answer is known: price impact should
be about c / depth with c near 1/2. The report lands in `results/simulated/report.md`. The
simulation recovers c ≈ 0.4 and a depth exponent of about 0.85.

The R² is lower than the paper's (about 23% vs 65%) because the simulated book is deliberately
crude (random order sizes, no real traders reacting to each other). The simulation is there to show
the code recovers the **slope and depth law** correctly, not to match the R².

## Step 2: NASDAQ stocks (LOBSTER sample files)

1. Go to <https://lobsterdata.com/info/DataSamples.php> and download the free sample files
   (AAPL, AMZN, GOOG, INTC, MSFT, June 21 2012). Level 1 is enough.
2. Unzip them into `data/lobster/`. You need pairs like
   `AAPL_2012-06-21_34200000_57600000_message_1.csv` and `..._orderbook_1.csv`.
3. Run:

```bash
python scripts/run_analysis.py lobster --folder data/lobster
```

One day per stock gives only 13 half-hour windows each. That's enough to check that your numbers
look like the paper's, but too few to say much about time of day or the depth law per stock. Treat
this as validation, and do the deep analysis on the crypto data.

## Step 3: record Coinbase data (start this as early as possible)

```bash
python scripts/record_coinbase.py                       # BTC-USD, ETH-USD, SOL-USD
```

* No account or API key needed. It uses Coinbase's public `level2_batch` and `matches` feeds.
* Leave it running for **2–4 weeks**. It reconnects by itself after drops, and each reconnection
  starts a new "segment" so OFI is never computed across a gap.
* Files go to `data/coinbase/<PRODUCT>/quotes_YYYY-MM-DD.csv.gz` and `trades_...`.
  Expect tens of MB per coin per day.
* Your computer must stay awake. On a Mac: `caffeinate -i python scripts/record_coinbase.py`.
  On Windows, set sleep to "Never" while plugged in. A free-tier cloud VM or an old laptop also works.
* It prints a status line every minute, including `missed_trades` (trade IDs skipped because the
  public feed dropped messages) and `reconnects`. Report both in your write-up.

**Known limitation:** `level2_batch` sends book updates in 50 ms batches, so several changes inside
one batch get netted together. The paper used every quote update. At 10-second intervals this matters
little, but say so.

## Step 4: run the crypto analysis and compare

```bash
python scripts/run_analysis.py coinbase --product BTC-USD ETH-USD SOL-USD
python scripts/compare_results.py results/lobster results/coinbase_BTC-USD_ETH-USD_SOL-USD
```

Use `--start 2027-01-05 --end 2027-01-25` to pick dates. Crypto has no closing bell, so the time-of-day
table groups by UTC hour instead of by half hour.

**Units:** price changes are measured in ticks of `--tick` dollars (default $0.01). R² doesn't depend
on units, so R² comparisons across markets are fair. The slope β does depend on units, which is
why the depth law (β × depth) is the right way to compare price impact across assets.

## What the report contains

| Section | What it answers |
|---|---|
| Comparison table | Your numbers next to the paper's: R² on OFI vs trades, significance, linearity, depth law |
| Depth law per asset | Does impact fall like 1/depth? Is λ = 1 rejected? |
| Predictive extension | Does OFI now predict the next 10 seconds? Out-of-sample R² vs predicting "no change", and direction hit rate |
| Time of day | Is impact highest when the book is thinnest? |
| Charts | Price vs OFI scatter, R² histograms, depth law (log-log), time-of-day profile |

## Methods, matching the paper

* **OFI:** the paper's e_n formula, summed over each 10-second interval (tested case by case in
  `tests/test_ofi.py`).
* **Price change:** mid-price change over the interval in ticks, using the last quote at or before each
  boundary, so nothing from the future leaks in.
* **Regressions:** ΔP = α + β·OFI by OLS, run separately in each half-hour window.
* **Depth:** event-weighted average of (bid size + ask size) / 2 in each window.
* **Depth law:** log β on log depth gives λ, then c from β = c / depth with λ = 1.
* **Trade imbalance:** buyer-initiated minus seller-initiated volume. LOBSTER marks which side was
  passive, and Coinbase gives the maker's side, so no guessing rule like the paper's quote test is needed.

## Predictive extension: avoiding fooling yourself

* The target is the **next** interval's price change. Predictors are depth-normalized OFI from the
  current interval and the two before it, all known at that time.
* Train on the first 70% of the data **in time order**, test on the last 30%. Never shuffle.
* Measure out-of-sample R² against forecasting zero, the honest baseline for price changes.
* Use Newey-West (HAC) t-stats, because 10-second returns are correlated with their neighbors.
* A tiny positive out-of-sample R² can still be real, but trading costs (the bid-ask spread) would
  likely eat it. Say that.

## Questions to be ready for in an interview

* Walk through e_n for a bid price increase, a bid price decrease, and an unchanged bid.
* Why do a market sell order and a bid cancellation count the same way?
* Why does the slope scale with 1 / (2 × depth)? Where does the 2 come from?
* Why is the paper's relation not a trading signal by itself?
* Why can't you shuffle the data for the predictive test?
* Why might crypto results differ? (24/7 trading, tiny tick size relative to price, bots, 50 ms batching)
* What's errors-in-variables, and how could it bias λ? (See the note in `ofi/simulate.py`.)
