"""Step 5: extra check on people who enrolled last. Descriptive only.

Trains on people who enrolled earlier and tests on the 20% who enrolled last.
PPMI gives enrolment as month and year, so everyone from the cut-off month goes
into the test group. It covers mostly baseline to year 1.

Run from the project folder:
    python src/05_late_enrolment.py --plan-agreed
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name[3:-3], ROOT / "src" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step3, step4 = load("03_forecast_mood.py"), load("04_compare_sets.py")


def rmse_interval(y, p, people, reps=10000, seed=0):
    """95% interval for RMSE, resampling whole people."""
    sums = pd.DataFrame({"e": (y - p) ** 2, "n": 1}).groupby(np.asarray(people)).sum().to_numpy()
    rng, n, draws = np.random.default_rng(seed), len(sums), []
    for start in range(0, reps, 500):
        e, size = (rng.multinomial(n, np.full(n, 1 / n), min(500, reps - start)) @ sums).T
        draws.append(np.sqrt(e / size))
    return np.quantile(np.concatenate(draws), [0.025, 0.975])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data" / "processed" / "main_visits.csv")
    ap.add_argument("--out", default=ROOT / "outputs")
    ap.add_argument("--sets", nargs="+", default=["mood", "movement", "symptoms"])
    ap.add_argument("--models", nargs="+",
                    default=["mean", "last_year", "ridge", "catboost", "tabpfn"])
    ap.add_argument("--plan-agreed", action="store_true")
    args = ap.parse_args()
    if args.sets != ["mood"] and not args.plan_agreed:
        raise SystemExit("This looks at real mood-movement links. Agree the analysis "
                         "plan first, then add --plan-agreed.")

    df = pd.read_csv(args.data, dtype={"PATNO": str}, parse_dates=["date", *step3.DATES])
    enrolled = pd.to_datetime(df.drop_duplicates("PATNO").set_index("PATNO")["ENROLL_DATE"],
                              format="%m/%Y")
    rows, preds = [], {}
    for name in args.sets:
        scores = step3.SETS[name]
        pairs = step3.apply_date_rules(step3.make_pairs(df, scores))
        features = step3.BACKGROUND + scores + [f"{s}_prev" for s in scores]
        when = enrolled[pairs["PATNO"].unique()].sort_values()
        cut = when.iloc[int(0.8 * len(when))]
        late = (pairs["PATNO"].map(enrolled) >= cut).to_numpy()
        train, test = pairs[~late], pairs[late]
        assert not set(train["PATNO"]) & set(test["PATNO"])
        print(f"{name}: enrolled from {cut:%m/%Y}: {test['PATNO'].nunique()} people, "
              f"{len(test)} pairs ({(test['wave'] == 0).mean():.0%} baseline to year 1); "
              f"training: {train['PATNO'].nunique()} people, {len(train)} pairs")
        for target in step3.TARGETS:
            y, now = test[f"{target}_next"].to_numpy(float), test[target].to_numpy(float)
            y_train = train[f"{target}_next"].to_numpy(float)
            for model in args.models:
                if model == "last_year":
                    p = now
                elif model == "mean":
                    p = np.full(len(y), y_train.mean())
                else:
                    m = step3.get_model(model, 0)
                    m.fit(train[features].astype(float), y_train)
                    p = np.asarray(m.predict(test[features].astype(float))).ravel()
                preds[name, target, model] = p
                lo, hi = rmse_interval(y, p, test["PATNO"])
                scored = step3.measures(y, p, now)
                if model == "mean":
                    scored["calibration_slope"] = np.nan
                rows.append({"set": name, "target": target, "model": model, **scored,
                             "RMSE_low": lo, "RMSE_high": hi})
    table = pd.DataFrame(rows).round(3)
    gains = []
    for step, old, new in step4.STEPS:
        for target in step3.TARGETS:
            for model in args.models:
                if model in ("mean", "last_year") or (new, target, model) not in preds:
                    continue
                gain, lo, hi, _ = step4.rmse_gain(test[f"{target}_next"].to_numpy(float),
                                                  preds[old, target, model],
                                                  preds[new, target, model], test["PATNO"])
                gains.append({"test": step, "target": target, "model": model,
                              "RMSE_gain": gain, "gain_low": lo, "gain_high": hi})
    Path(args.out).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(args.out) / "late_enrolment.csv", index=False)
    print(table.to_string(index=False))
    if gains:
        gains = pd.DataFrame(gains).round(4)
        gains.to_csv(Path(args.out) / "late_enrolment_gains.csv", index=False)
        print(gains.to_string(index=False))


if __name__ == "__main__":
    main()
