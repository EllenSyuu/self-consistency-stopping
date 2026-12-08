"""Heavy-tail check of E[e * 1{false}] for fixed-n MMC e-values on one distribution.

    python research/scripts/tie_tail.py --p 0.45 0.45 0.10 --n 64 --reps 200000

Reports the mean of e * 1{false} in independent batches (a stable error bar for a heavy
tail) and the largest values seen. Synthetic only.
"""
from __future__ import annotations

import argparse

import numpy as np

from scstop import MartingaleMajorityCertificate
from scstop.multiple import mmc_evalue

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, nargs="+", default=[0.45, 0.45, 0.10])
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--reps", type=int, default=200000)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    p = np.asarray(args.p) / np.sum(args.p)
    top = np.flatnonzero(p == p.max())
    mode = int(top[0]) if len(top) == 1 else None
    rng = np.random.default_rng(args.seed)
    rule = MartingaleMajorityCertificate(epsilon=1e-300, budget=args.n)
    values = np.empty(args.reps)
    for r in range(args.reps):
        answer, e = mmc_evalue(rule, rng.choice(len(p), size=args.n, p=p))
        values[r] = e if (mode is None or answer != mode) else 0.0
    batch_means = values.reshape(args.batches, -1).mean(axis=1)
    se = batch_means.std(ddof=1) / np.sqrt(args.batches)
    print(f"p={p.round(3).tolist()} n={args.n} reps={args.reps}")
    print(f"mean e*1{{false}} = {values.mean():.4f}  (batch-means 95% CI ±{1.96 * se:.4f})")
    print(f"batch means: min {batch_means.min():.3f}, median {np.median(batch_means):.3f}, max {batch_means.max():.3f}")
    print("largest values:", np.sort(values)[-5:].round(1).tolist())
    print(f"share of mean from top 10 runs: {np.sort(values)[-10:].sum() / values.sum():.2%}")
