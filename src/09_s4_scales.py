"""Step 9 (exploratory): do autonomic, sleepiness and smell scales improve the forecast?

S4 = S3 + SCOPA-AUT, Epworth and UPSIT (this year) + SCOPA-AUT and Epworth (last year),
tested against S3. Added after the S1-S3 results were known. S1-S3 do not change:
the rows, folds and S3 predictions are read from outputs/predictions_symptoms.csv.
See docs/CLAUDE_CODE_EXTRA_ANALYSIS.md.

Run from the project folder:
    python src/09_s4_scales.py --coverage     (scores only, no models)
    python src/09_s4_scales.py
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "outputs"
SMELL_FILE = "University_of_Pennsylvania_Smell_Identification_Test_UPSIT"
SCALES = ["scopa", "ess", "upsit", "scopa_prev", "ess_prev"]
NO_SMELL = ["scopa", "ess", "scopa_prev", "ess_prev"]
EXPECTED = {"scopa": 99.5, "ess": 99.5, "upsit": 77}     # % of pairs
RISES = {"gds": 3, "stai_trait": 10}


def module(name):
    spec = importlib.util.spec_from_file_location(name[3:-3], ROOT / "src" / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


step1, step3, step4 = (module(n) for n in
                       ["01_build_dataset.py", "03_forecast_mood.py", "04_compare_sets.py"])
TARGETS = step3.TARGETS


def show(n):
    return "fewer than 5" if 0 < n < 5 else int(n)


def visit_scores():
    """SCOPA-AUT and Epworth totals, one per person and visit, with their month."""
    s = step1.load(RAW, "SCOPA-AUT")
    items = s[[f"SCAU{i}" for i in range(1, 22)]].copy()
    bladder = [f"SCAU{i}" for i in range(8, 14)]
    items[bladder] = items[bladder].replace(9, 3)         # 9 = uses a catheter
    assert items.stack().dropna().between(0, 3).all()
    s["scopa"] = items.sum(axis=1, min_count=21)
    e = step1.load(RAW, "Epworth_Sleepiness_Scale")
    items = e[[f"ESS{i}" for i in range(1, 9)]]
    assert items.stack().dropna().between(0, 3).all()
    e["ess"] = items.sum(axis=1, min_count=8)
    out = step1.one_per_visit(s, ["scopa"]).merge(
        step1.one_per_visit(e, ["ess"]), on=["PATNO", "EVENT_ID"], how="outer")
    out["wave"] = out["EVENT_ID"].map(step1.WAVES)
    return out.dropna(subset=["wave"]).drop(columns="EVENT_ID")


def add_scales(pairs):
    """Add the new scores. Nothing dated after the feature month is kept."""
    v = visit_scores()
    x = pairs.merge(v, on=["PATNO", "wave"], how="left")
    x = x.merge(v.assign(wave=v["wave"] + 1), on=["PATNO", "wave"], how="left",
                suffixes=("", "_prev"))
    for s in ["scopa", "ess"]:
        for end in ["", "_prev"]:
            late = x[f"date_{s}{end}"] > x["date"]
            print(f"  {s}{end}: set to missing, dated after the feature month: {show(late.sum())}")
            x.loc[late, f"{s}{end}"] = np.nan
    u = step1.load(RAW, SMELL_FILE)
    u = u.assign(upsit=u["TOTAL_CORRECT"], tested=step1.month(u["INFODT"])).dropna(
        subset=["upsit", "tested"])
    assert u["upsit"].between(0, 40).all()
    u = u[u["tested"] >= "2010-01-01"].groupby(["PATNO", "tested"], as_index=False)["upsit"].mean()
    x["row"] = np.arange(len(x))
    x = pd.merge_asof(x.sort_values("date"), u.sort_values("tested"), left_on="date",
                      right_on="tested", by="PATNO", direction="backward").sort_values("row")
    x = x.drop(columns="row").reset_index(drop=True)
    assert len(x) == len(pairs) and (x["PATNO"].to_numpy() == pairs["PATNO"].to_numpy()).all()
    assert not (x["tested"] > x["date"]).any()
    return x


def coverage(x):
    groups = {"all pairs": x["wave"] >= 0, "RBD": x["grp_rbd"] == 1,
              "smell loss": x["grp_smell"] == 1, "gene carrier": x["grp_gene"] == 1,
              "none of the three": x[["grp_rbd", "grp_smell", "grp_gene"]].sum(axis=1) == 0}
    rows = []
    for name, k in groups.items():
        if x.loc[k, "PATNO"].nunique() < 5:
            rows.append({"group": name, "pairs": "hidden", "people": "fewer than 5"})
            continue
        row = {"group": name, "pairs": show(k.sum()), "people": show(x.loc[k, "PATNO"].nunique())}
        for s in SCALES:
            n = x.loc[k, s].notna().sum()
            small = 0 < n < 5 or 0 < k.sum() - n < 5
            row[f"{s}_%"] = "hidden" if small and name != "all pairs" else round(100 * n / k.sum(), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage", action="store_true")
    args = ap.parse_args()

    # Same rows and folds as S3
    old = pd.read_csv(OUT / "predictions_symptoms.csv", dtype={"PATNO": str})
    df = pd.read_csv(ROOT / "data" / "processed" / "main_visits.csv", dtype={"PATNO": str},
                     parse_dates=["date", *step3.DATES])
    base = step3.SETS["symptoms"]
    pairs = step3.apply_date_rules(step3.make_pairs(df, base))
    s3 = step3.BACKGROUND + base + [f"{s}_prev" for s in base]
    same = ["PATNO", "wave", *TARGETS, *[f"{t}_next" for t in TARGETS]]
    assert len(old) == 4315 and (pairs[same].to_numpy() == old[same].to_numpy()).all()
    folds = old[[c for c in old if c.startswith("fold_")]]
    x = add_scales(pairs)

    cover = coverage(x)
    stats = x[SCALES].agg(["count", "mean", "std"]).T
    cover.to_csv(OUT / "s4_coverage.csv", index=False)
    stats.to_csv(OUT / "s4_scores.csv")
    print(stats.round(2).to_string(), "\n")
    print(cover.to_string(index=False), "\n")
    for s, expected in EXPECTED.items():
        if abs(100 * x[s].notna().mean() - expected) > 5:
            raise SystemExit(f"STOP: {s} coverage is more than 5 points from what was expected.")
    if args.coverage:
        return

    # The ridge S3 predictions must come out exactly as saved
    for t in TARGETS:
        again, _ = step3.cross_validate(x, s3, t, "ridge", folds)
        assert np.allclose(again, old[f"{t}_ridge"], atol=1e-8), "S3 is not reproduced"
    print("S3 ridge predictions reproduced from the same rows and folds")

    # Train. Saved after every model, so a stopped run can continue.
    file = OUT / "predictions_s4.csv"
    preds = pd.read_csv(file, dtype={"PATNO": str}) if file.exists() else old[same + list(folds)].copy()
    assert preds[same + list(folds)].equals(old[same + list(folds)])
    for label, extra, models in [("s4", SCALES, ["tabpfn"]), ("no_smell", NO_SMELL, ["tabpfn"]),
                                 ("s4", SCALES, ["ridge", "catboost"])]:
        for m in models:
            for t in TARGETS:
                if f"{t}_{m}_{label}" not in preds:
                    p, _ = step3.cross_validate(x, s3 + extra, t, m, folds)
                    preds[f"{t}_{m}_{label}"] = p
                    preds.to_csv(file, index=False)
                    print("trained", label, m, t, flush=True)

    # Results
    rows, tests, checks, rises = [], [], [], []
    every = x[["scopa", "ess", "upsit"]].notna().all(axis=1).to_numpy()
    for t, size in RISES.items():
        y, now, who = old[f"{t}_next"].to_numpy(float), old[t].to_numpy(float), old["PATNO"]
        for m in ["mean", "ridge", "catboost", "tabpfn"]:
            for label, p in [("S3", old[f"{t}_{m}"])] + (
                    [("S4", preds[f"{t}_{m}_s4"])] if m != "mean" else []):
                r = step3.measures(y, p.to_numpy(), now)
                if m == "mean":
                    label, r["calibration_slope"] = "none", np.nan
                rows.append({"target": t, "model": m, "set": label, **r})
        a, b, c = (d.to_numpy() for d in [old[f"{t}_tabpfn"], preds[f"{t}_tabpfn_s4"],
                                          preds[f"{t}_tabpfn_no_smell"]])
        gain, lo, hi, pv = step4.rmse_gain(y, a, b, who)
        tests.append({"test": "S4 vs S3", "target": t, "RMSE_gain": gain, "gain_low": lo,
                      "gain_high": hi, "p": pv})
        for name, k, new in [("1: pairs with all three scores", every, b),
                             ("2: S3 + SCOPA-AUT and Epworth, all pairs", every | True, c)]:
            gain, lo, hi, _ = step4.rmse_gain(y[k], a[k], new[k], who[k])
            checks.append({"check": name, "target": t, "pairs": k.sum(), "people": who[k].nunique(),
                           "RMSE_gain": gain, "gain_low": lo, "gain_high": hi})
        up = (y - now) >= size
        for label, p in [("S3", a), ("S4", b)]:
            rises.append({"target": t, "rise": f"{size}+", "set": label, "pairs": show(up.sum()),
                          "actual_rise": (y - now)[up].mean(), "predicted_rise": (p - now)[up].mean()})
    tests = pd.DataFrame(tests)
    tests["p_holm"] = step4.holm(tests["p"])               # across these two tests only
    for name, table in [("forecast_s4", pd.DataFrame(rows)), ("tests_s4", tests),
                        ("checks_s4", pd.DataFrame(checks)), ("large_rises_s4", pd.DataFrame(rises))]:
        table.round(4).to_csv(OUT / f"{name}.csv", index=False)
        print("\n" + table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
