"""Benchmark-level selection with e-values (research, v0.3).

`e_bh` is the e-Benjamini-Hochberg procedure (Wang and Ramdas, 2022): given e-values
e_1..e_m and a level alpha, reject the k* largest, k* = max{k : e_(k) >= m / (alpha k)}.
Its FDR bound rests on one fact: rejecting j implies 1{j rejected} / R <= alpha e_j / m, so

    FDR <= (alpha / m) * sum_j E[e_j * 1{j is a false claim}].

The bound is <= alpha whenever E[e_j * 1{claim j is false}] <= 1 for every j, under any
dependence between questions.

`mmc_evalue` reads the e-value of the Martingale Majority Certificate for one question: the
smaller of its two e-processes when it returned. **Whether that number satisfies
E[e * 1{returned answer is not the mode}] <= 1 is not established.** MMC re-chooses the
leader from the data at every draw, so the claim being certified is itself data-dependent;
the paper's Theorem 3.1 controls the e-processes under a per-round null, not this quantity.
`research/benchmark_fdr.md` states the gap and `research/scripts/benchmark_fdr.py`
measures the quantity by simulation. Treat `e_bh` on MMC e-values as experimental.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .rules import MartingaleMajorityCertificate


def e_bh(evalues: Sequence[float] | np.ndarray, alpha: float) -> np.ndarray:
    """Boolean mask of the hypotheses e-BH rejects at level alpha."""
    e = np.asarray(evalues, dtype=float)
    if e.ndim != 1 or np.isnan(e).any() or (e < 0).any():
        raise ValueError("e-values must be a 1-d array of non-negative numbers")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    m = e.size
    reject = np.zeros(m, dtype=bool)
    if m == 0:
        return reject
    order = np.argsort(-e, kind="stable")
    k = np.arange(1, m + 1)
    passed = e[order] >= m / (alpha * k)
    if passed.any():
        reject[order[: int(np.flatnonzero(passed)[-1]) + 1]] = True
    return reject


def mmc_evalue(rule: MartingaleMajorityCertificate, stream: np.ndarray) -> tuple[int | None, float]:
    """(returned answer, e-value) of MMC on one stream: min of its two e-processes at return.

    Experimental: see the module docstring for what is and is not known about its validity.
    """
    decision, log_run, log_oth = rule.trace(stream)
    return decision.answer, float(np.exp(min(log_run, log_oth)))
