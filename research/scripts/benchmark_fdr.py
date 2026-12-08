"""Can MMC's e-values be combined across questions with e-BH? A Monte Carlo check.

e-BH controls the false discovery rate at alpha if every question's e-value satisfies

    E[e * 1{returned answer is not the unique mode}] <= 1.             (*)

For MMC this is not proved (the leader is re-chosen from the data). This script estimates
the left side of (*) on synthetic answer distributions chosen to stress leader changes, for
two ways of reading the e-value:

- "stopped": MMC as published (stop when both e-processes reach 1/epsilon, or at the budget);
- "fixed":   run both e-processes to a fixed number of samples, no early stopping.

It then mixes questions into synthetic benchmarks and reports the realised FDP of e-BH.
Synthetic only; no model outputs. A unique mode is required for a claim to be true: on an
exact tie every certification is counted as false.

    python research/scripts/benchmark_fdr.py --reps 1000 --out research/results/benchmark_fdr.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from scstop import MartingaleMajorityCertificate
from scstop.multiple import e_bh, mmc_evalue

CASES = {
    "one answer 0.90": [0.90, 0.10],
    "two answers 0.70/0.30": [0.70, 0.30],
    "two answers 0.55/0.45": [0.55, 0.45],
    "two answers, tie 0.50/0.50": [0.50, 0.50],
    "three answers 0.40/0.35/0.25": [0.40, 0.35, 0.25],
    "three answers 0.36/0.34/0.30": [0.36, 0.34, 0.30],
    "three answers, tie 0.45/0.45/0.10": [0.45, 0.45, 0.10],
    "mode 0.50 + runner-up 0.48 + noise 0.02": [0.50, 0.48, 0.02],
    "five answers 0.30/0.28/0.14/0.14/0.14": [0.30, 0.28, 0.14, 0.14, 0.14],
}


def unique_mode(p: np.ndarray) -> int | None:
    top = np.flatnonzero(p == p.max())
    return int(top[0]) if len(top) == 1 else None


def per_case(rng: np.random.Generator, reps: int, epsilon: float, budget: int, fixed_n: int) -> dict:
    stopped_rule = MartingaleMajorityCertificate(epsilon=epsilon, budget=budget)
    fixed_rule = MartingaleMajorityCertificate(epsilon=1e-300, budget=fixed_n)  # never stops early
    out = {}
    for name, probs in CASES.items():
        p = np.asarray(probs, dtype=float)
        mode = unique_mode(p)
        row = {}
        for label, rule, n in (("stopped", stopped_rule, budget), ("fixed", fixed_rule, fixed_n)):
            products = np.empty(reps)
            false_cert = 0
            for r in range(reps):
                stream = rng.choice(len(p), size=n, p=p)
                answer, e = mmc_evalue(rule, stream)
                false = answer is None or mode is None or answer != mode
                products[r] = e if false else 0.0
                if label == "stopped":
                    false_cert += int(false and e >= 1 / epsilon)
            mean = float(products.mean())
            se = float(products.std(ddof=1) / math.sqrt(reps))
            row[label] = {"mean_e_false": mean, "se": se, "upper95": mean + 1.96 * se}
            if label == "stopped":
                row[label]["false_certification_rate"] = false_cert / reps
        out[name] = row
    return out


def benchmarks(rng: np.random.Generator, trials: int, m: int, alpha: float, fixed_n: int) -> dict:
    rule = MartingaleMajorityCertificate(epsilon=1e-300, budget=fixed_n)
    names = list(CASES)
    fdp, rejected, true_found = [], [], []
    for _ in range(trials):
        picks = rng.integers(0, len(names), size=m)
        evalues, false = np.empty(m), np.empty(m, dtype=bool)
        for j, c in enumerate(picks):
            p = np.asarray(CASES[names[c]])
            answer, evalues[j] = mmc_evalue(rule, rng.choice(len(p), size=fixed_n, p=p))
            mode = unique_mode(p)
            false[j] = answer is None or mode is None or answer != mode
        rej = e_bh(evalues, alpha)
        r = int(rej.sum())
        fdp.append((rej & false).sum() / r if r else 0.0)
        rejected.append(r)
        true_found.append(int((rej & ~false).sum()))
    mean = float(np.mean(fdp))
    se = float(np.std(fdp, ddof=1) / math.sqrt(trials))
    return {"m": m, "alpha": alpha, "fixed_n": fixed_n, "trials": trials, "fdr": mean,
            "fdr_upper95": mean + 1.96 * se, "mean_rejected": float(np.mean(rejected)),
            "mean_true_certified": float(np.mean(true_found))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--epsilon", type=float, default=0.1)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--fixed-n", type=int, default=64)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--m", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    results = {
        "settings": vars(args) | {"out": str(args.out) if args.out else None},
        "per_case": per_case(rng, args.reps, args.epsilon, args.budget, args.fixed_n),
        "benchmark": benchmarks(rng, args.trials, args.m, args.alpha, args.fixed_n),
    }
    print(f"E[e * 1{{false}}] per case (must be <= 1 for e-BH), {args.reps} runs each")
    print(f"{'case':44s} {'stopped':>18s} {'fixed n=' + str(args.fixed_n):>18s}")
    for name, row in results["per_case"].items():
        s, f = row["stopped"], row["fixed"]
        print(f"{name:44s} {s['mean_e_false']:8.3f} ±{1.96 * s['se']:6.3f}   "
              f"{f['mean_e_false']:8.3f} ±{1.96 * f['se']:6.3f}")
    b = results["benchmark"]
    print(f"\ne-BH on fixed-n MMC e-values: m={b['m']}, alpha={b['alpha']}: FDR {b['fdr']:.4f} "
          f"(upper 95% {b['fdr_upper95']:.4f}), mean certified {b['mean_rejected']:.1f}, "
          f"of which true {b['mean_true_certified']:.1f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
