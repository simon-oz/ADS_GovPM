"""Recalculate system and layer summaries from the final ADGP indicator scores."""

import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
from scipy.stats import t

SCORES = Path(__file__).resolve().parents[1] / "data/assessment/scores_final.csv"
ITEMS = [f"L{i}{letter}" for i in range(1, 5) for letter in "abc"]
LAYERS = {"L1": slice(0, 3), "L1b and L1c": slice(1, 3), "L2": slice(3, 6),
          "L3": slice(6, 9), "L4": slice(9, 12)}
# Fixed for this replication. Each draw resamples complete systems.
SEED = 20260328
DRAWS = 5000


def read_scores(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    names = [row["system"].strip() for row in rows]
    primary = np.array([row["sample"] == "Primary" for row in rows])
    if len(rows) != 16 or len(set(names)) != 16 or not all(names) or primary.sum() != 11:
        raise ValueError("Expected 16 unique systems, including 11 primary systems.")
    if any(not flag and not row["sample"].startswith("Sensitivity (")
           for row, flag in zip(rows, primary, strict=True)):
        raise ValueError("Unknown sample label.")
    scores = np.array([[float(row[k]) for k in ITEMS] for row in rows])
    if not np.isin(scores, [0, 0.5, 1]).all():
        raise ValueError("Every indicator must be 0, 0.5 or 1.")
    return names, primary, scores


def display(value):
    return str(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def summarise(title, values, bootstrap=None):
    totals = values.sum(axis=1)
    n = len(totals)
    mean, sd = totals.mean(), totals.std(ddof=1)
    margin = t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    print(f"\n{title} (n = {n})")
    print(f"Mean {mean:.2f}/12, SD {sd:.2f}, median {np.median(totals):g}, "
          f"range {totals.min():g} to {totals.max():g}")
    if bootstrap is not None:
        print(f"95% t interval for mean {mean - margin:.2f} to {mean + margin:.2f}")
    for label, cols in LAYERS.items():
        part = values[:, cols]
        rates = part.mean(axis=1) * 100
        line = (f"{label:12}  {display(part.sum(axis=1).mean())}/{part.shape[1]}   "
                f"{rates.mean():5.1f}%")
        if bootstrap is not None:
            lower, upper = np.percentile(rates[bootstrap].mean(axis=1), [2.5, 97.5])
            line += f"   95% bootstrap interval {lower:.1f}% to {upper:.1f}%"
        print(line)


def main():
    names, primary, scores = read_scores(SCORES)
    met = (scores == 1).astype(int)
    print("Full credit only. The last column includes partial credit.")
    print(f"{'System':22} {'Sample':12} L1  L2  L3  L4  Total  With partial")
    for name, flag, row, original in zip(names, primary, met, scores, strict=True):
        layers = row.reshape(4, 3).sum(axis=1)
        counts = "  ".join(f"{v:2d}" for v in layers)
        group = "Primary" if flag else "Sensitivity"
        print(f"{name:22} {group:12} {counts}  {row.sum():5d}  {original.sum():12g}")

    binary = met[primary]
    n, k = binary.shape
    rng = np.random.default_rng(SEED)
    draw = rng.integers(0, n, size=(DRAWS, n))
    print(f"\nSystem bootstrap with {DRAWS:,} draws, seed {SEED}")
    summarise("Primary systems, full credit only", binary, draw)
    # Use the same variance denominator for items and totals.
    variance = binary.sum(axis=1).var()
    if variance > 0:
        kr20 = k / (k - 1) * (1 - binary.var(axis=0).sum() / variance)
        print(f"KR-20 for the 12 binary indicators {kr20:.4f}")
    else:
        print("KR-20 is undefined because the totals have zero variance.")
    summarise("Primary systems, including partial credit", scores[primary], draw)
    summarise("All systems, full credit only", met)


if __name__ == "__main__":
    main()
