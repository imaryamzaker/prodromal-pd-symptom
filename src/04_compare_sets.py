"""Step 4: do movement and other symptoms improve the forecast?

Runs the four confirmatory tests in docs/ANALYSIS_PLAN.md: S2 against S1 and S3
against S2, for depression and anxiety, using TabPFN. Each test is the drop in
RMSE, with a paired bootstrap that resamples whole people, and Holm correction
across the four tests. Predictions are already averaged over the repeats.

Tests are two-sided, but a benefit is claimed only if RMSE improves. The test is
cautious, so a non-significant result does not rule out a small benefit.

Run step 3 for all three sets first, then from the project folder:
    python src/04_compare_sets.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["gds", "stai_trait"]
STEPS = [("S2 vs S1", "mood", "movement"), ("S3 vs S2", "movement", "symptoms")]


def rmse_gain(y, p_old, p_new, people, reps=10000, seed=0):
    """Drop in RMSE (positive = the larger set is better), 95% interval, p-value."""
    errors = np.column_stack([(y - p_old) ** 2, (y - p_new) ** 2, np.ones(len(y))])
    sums = pd.DataFrame(errors).groupby(np.asarray(people)).sum().to_numpy()
    rng, n, draws = np.random.default_rng(seed), len(sums), []
    for start in range(0, reps, 500):     # in blocks, to save memory
        times = rng.multinomial(n, np.full(n, 1 / n), min(500, reps - start))
        old, new, size = (times @ sums).T
        draws.append(np.sqrt(old / size) - np.sqrt(new / size))
    draws = np.concatenate(draws)
    old, new, size = sums.sum(0)
    tail = min((draws <= 0).sum(), (draws >= 0).sum())
    p = min(1.0, 2 * (tail + 1) / (reps + 1))           # two-sided
    return np.sqrt(old / size) - np.sqrt(new / size), *np.quantile(draws, [0.025, 0.975]), p


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out


def compare(preds, model="tabpfn", reps=10000):
    """The four tests. preds holds one table of predictions per feature set."""
    first = preds["mood"]
    same = ["PATNO", "wave", *[f"{t}_next" for t in TARGETS],
            *[c for c in first if c.startswith("fold_")]]
    for name, table in preds.items():
        if not table[same].equals(first[same]):
            raise SystemExit(f"'{name}' does not use the same rows and folds as 'mood'. "
                             "Run step 3 again for every set.")
    rows = []
    for step, old, new in STEPS:
        for target in TARGETS:
            col = f"{target}_{model}"
            gain, lo, hi, p = rmse_gain(first[f"{target}_next"].to_numpy(float),
                                        preds[old][col].to_numpy(),
                                        preds[new][col].to_numpy(), first["PATNO"], reps)
            rows.append({"test": step, "target": target, "RMSE_gain": gain,
                         "gain_low": lo, "gain_high": hi, "p": p})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p"])
    table["significant"] = table["p_holm"] < 0.05
    table["conclusion"] = np.select(
        [table["significant"] & (table["RMSE_gain"] > 0), table["significant"]],
        ["benefit", "adding these features did not help this model"],
        "not significant (a small benefit is not ruled out)")
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=ROOT / "outputs")
    ap.add_argument("--strict-dates", action="store_true")
    args = ap.parse_args()
    end = "_strict" if args.strict_dates else ""
    preds = {}
    for name in ["mood", "movement", "symptoms"]:
        file = Path(args.out) / f"predictions_{name}{end}.csv"
        if not file.exists():
            raise SystemExit(f"Missing {file.name}. Run step 3 with --set {name} first.")
        preds[name] = pd.read_csv(file, dtype={"PATNO": str})
    table = compare(preds)
    table.round(4).to_csv(Path(args.out) / f"confirmatory_tests{end}.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
