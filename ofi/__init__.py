"""Replication of Cont, Kukanov & Stoikov (2014), "The Price Impact of Order Book Events".

Modules
-------
ofi         Order flow imbalance (OFI) and the per-interval table the regressions use.
regression  The paper's regressions, the depth law, and the predictive extension.
simulate    A synthetic order book with a known answer, used to test the pipeline.
loaders     Readers for LOBSTER sample files and for data recorded from Coinbase.
"""
