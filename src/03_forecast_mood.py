"""Step 3: machine learning. Predict next year's depression and anxiety scores.

Feature sets are added one at a time, to see what each one is worth:
    mood      S1: past mood + background        (safe to run now)
    movement  S2: S1 + UPDRS II and III         (only after the plan is agreed)
    symptoms  S3: S2 + sleep, fatigue, pain, constipation, MoCA   (same)

All visits from one person stay in the same fold, so no one is in both the
training and the test data. Every set and model uses the same rows and folds;
the fold numbers are saved with the predictions.

Pairs that break the date rules in the plan are removed first. The rules use the
dates of all S1 to S3 scores, so every set keeps the same rows. --strict-dates is
the sensitivity check, and its files end in _strict.

Run from the project folder:
    python src/03_forecast_mood.py
    python src/03_forecast_mood.py --models last_year mean ridge catboost tabpfn
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["gds", "stai_trait"]
MOOD = ["gds", "stai_trait", "stai_state"]
BACKGROUND = ["wave", "age", "male", "educ_years", "grp_rbd", "grp_smell",
              "grp_gene", "antidepressant", "anxiety_med", "clonazepam"]
MOVEMENT = ["updrs2", "updrs3"]
SYMPTOMS = ["moca", "sleep", "fatigue", "pain", "constipation"]
SETS = {"mood": MOOD, "movement": MOOD + MOVEMENT,
        "symptoms": MOOD + MOVEMENT + SYMPTOMS}
# When each score was taken (both STAI scores share one date)
DATES = [f"date_{s}" for s in ["gds", "stai_state", *MOVEMENT, *SYMPTOMS]]
TARGET_DATES = ["date_gds", "date_stai_state"]


def make_pairs(df, scores):
    """One row = this year's visit (features) and next year's scores (target)."""
    now = df[["PATNO", *BACKGROUND, *scores, "date", *DATES]]
    before = df[["PATNO", "wave", *scores, *DATES]].assign(wave=df["wave"] + 1)
    after = df[["PATNO", "wave", *TARGETS, "date", *TARGET_DATES]].assign(wave=df["wave"] - 1)
    x = now.merge(before, on=["PATNO", "wave"], how="left", suffixes=("", "_prev"))
    x = x.merge(after, on=["PATNO", "wave"], suffixes=("", "_next"))
    return x.sort_values(["PATNO", "wave"]).reset_index(drop=True)


def apply_date_rules(pairs, strict=False):
    """Remove pairs that break the date rules in the plan, and print the counts."""
    def months(d):
        return d.dt.year * 12 + d.dt.month
    now, after = months(pairs["date"]), months(pairs["date_next"])
    taken = pairs[DATES + [f"{d}_prev" for d in DATES]].apply(months)
    target = pairs[[f"{d}_next" for d in TARGET_DATES]].apply(months)
    rules = {"next-year visit not later than feature visit": after <= now,
             "target score dated on or before feature visit": target.le(now, axis=0).any(axis=1),
             "score dated over 3 months after feature visit": taken.gt(now + 3, axis=0).any(axis=1),
             "score dated on or after next-year visit": taken.ge(after, axis=0).any(axis=1)}
    if strict:
        rules["score dated in a later month than feature visit"] = taken.gt(now, axis=0).any(axis=1)
    bad = pd.DataFrame(rules)
    for rule, n in [*bad.sum().items(), ("any rule (removed)", bad.any(axis=1).sum())]:
        print(f"  {rule}: {'fewer than 5' if 0 < n < 5 else n} pairs")
    return pairs[~bad.any(axis=1)].reset_index(drop=True)


def get_model(name, seed):
    if name == "ridge":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             StandardScaler(), RidgeCV(np.logspace(-1, 4, 20)))
    if name == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=400, learning_rate=0.03, depth=4,
                                 loss_function="RMSE", random_seed=seed, verbose=0,
                                 allow_writing_files=False)
    if name == "tabpfn":  # weights run on this computer; nothing is uploaded
        from tabpfn import TabPFNRegressor
        return TabPFNRegressor(random_state=seed)
    if name == "tabicl":
        from tabicl import TabICLRegressor
        return TabICLRegressor(random_state=seed)
    raise ValueError(name)


def make_folds(pairs, repeats, folds=5):
    """Fold number of every row, one column per repeat. Depends only on the people."""
    people, out = pairs["PATNO"].to_numpy(), {}
    for r in range(repeats):
        fold = np.empty(len(pairs), int)
        split = GroupKFold(folds, shuffle=True, random_state=r).split(people, groups=people)
        for k, (_, te) in enumerate(split):
            fold[te] = k
        out[f"fold_{r}"] = fold
    return pd.DataFrame(out)


def cross_validate(pairs, features, target, model, folds):
    """Predictions for people not used in training, averaged over the repeats."""
    y = pairs[f"{target}_next"].to_numpy(float)
    if model == "last_year":
        return pairs[target].to_numpy(float), y
    x = pairs[features].astype(float)
    total = np.zeros(len(y))
    for r, col in enumerate(folds):
        fold = folds[col].to_numpy()
        for k in np.unique(fold):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            if model == "mean":
                total[te] += y[tr].mean()
            else:
                m = get_model(model, r)
                m.fit(x.iloc[tr], y[tr])
                total[te] += np.asarray(m.predict(x.iloc[te])).ravel()
    return total / folds.shape[1], y


def measures(y, p, now):
    """Change = next year minus this year. "Same as last year" predicts no change."""
    sse, change, p_change = ((y - p) ** 2).sum(), y - now, p - now
    return {
        "RMSE": np.sqrt(sse / len(y)),
        "R2": 1 - sse / ((y - y.mean()) ** 2).sum(),
        "R2_change": 1 - sse / ((change - change.mean()) ** 2).sum(),
        "spearman_change": spearmanr(change, p_change)[0] if np.ptp(p_change) else np.nan,
        "MAE": np.abs(y - p).mean(),
        "calibration_slope": np.polyfit(p, y, 1)[0]}   # 1 = ideal, below 1 = too extreme


def bootstrap(gain, people, reps=2000, seed=0):
    """95% interval for a mean gain, resampling whole people."""
    g = pd.DataFrame({"p": people, "g": gain}).groupby("p")["g"].agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(g), (reps, len(g)))
    vals = g["sum"].to_numpy()[pick].sum(1) / g["size"].to_numpy()[pick].sum(1)
    return np.quantile(vals, [0.025, 0.975])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data" / "processed" / "main_visits.csv")
    ap.add_argument("--out", default=ROOT / "outputs")
    ap.add_argument("--set", choices=SETS, default="mood")
    ap.add_argument("--models", nargs="+",
                    default=["mean", "last_year", "ridge", "catboost"])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--strict-dates", action="store_true")
    ap.add_argument("--plan-agreed", action="store_true")
    args = ap.parse_args()
    if args.set != "mood" and not args.plan_agreed:
        raise SystemExit("This looks at real mood-movement links. Agree the analysis "
                         "plan first, then add --plan-agreed.")

    if "mean" not in args.models:      # the reference for the change measures
        args.models.insert(0, "mean")

    df = pd.read_csv(args.data, dtype={"PATNO": str}, parse_dates=["date", *DATES])
    scores = SETS[args.set]
    pairs = apply_date_rules(make_pairs(df, scores), args.strict_dates)
    features = BACKGROUND + scores + [f"{s}_prev" for s in scores]
    people = pairs["PATNO"].to_numpy()
    print(f"Feature set: {args.set}   People: {len(set(people))}   "
          f"Year-to-year pairs: {len(pairs)}")

    folds = make_folds(pairs, args.repeats)
    keep = ["PATNO", "wave", *TARGETS, *[f"{t}_next" for t in TARGETS]]
    rows, preds = [], pd.concat([pairs[keep], folds], axis=1)
    for target in TARGETS:
        base, y = cross_validate(pairs, features, target, "last_year", folds)
        for model in args.models:
            p, _ = cross_validate(pairs, features, target, model, folds)
            preds[f"{target}_{model}"] = p
            scored = measures(y, p, base)
            if model == "mean":    # almost constant, so a slope means nothing
                scored["calibration_slope"] = np.nan
            gain = np.abs(y - base) - np.abs(y - p)
            lo, hi = bootstrap(gain, people)
            rows.append({
                "target": target, "model": model, **scored,
                "MAE_gain_vs_last_year": gain.mean(), "gain_low": lo, "gain_high": hi})
    table = pd.DataFrame(rows).round(3)
    name = args.set + ("_strict" if args.strict_dates else "")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(args.out) / f"forecast_{name}.csv", index=False)
    preds.to_csv(Path(args.out) / f"predictions_{name}.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
