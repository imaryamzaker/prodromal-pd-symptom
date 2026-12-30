"""Step 6: two additions for the course paper. The main analysis does not change.

1. How many prodromal people have MRI, Opal gait and Axivity data together, and
   how many of them have two or more mood visits.
2. How well S1 and S3 (TabPFN) forecast large yearly rises.

Run after step 3, from the project folder:
    python src/06_overlap_and_rises.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NOVEMBER, OUT = ROOT / "data" / "raw" / "november", ROOT / "outputs"
RISES = {"gds": 3, "stai_trait": 10}


def show(n):
    return "fewer than 5" if 0 < n < 5 else int(n)


def overlap():
    def people(name):
        d = pd.read_csv(NOVEMBER / name, dtype={"PATNO": str}, low_memory=False)
        d = d[d["cohort"] == "Prodromal"]
        return set(d.loc[d["mri_qc_pass"] == 1, "PATNO"] if "mri_qc_pass" in d else d["PATNO"])

    mri = people("aim1_mri_mood.csv")
    opal = people("aim2_opals_gait_mood.csv")
    axivity = people("aim2_axivity_freeliving_mood.csv")
    every = mri & opal & axivity
    # A mood visit has both GDS and STAI, before any PD diagnosis or medication
    v = pd.read_csv(ROOT / "data" / "processed" / "all_visits.csv", dtype={"PATNO": str})
    v = v[~v["after_pd"]].dropna(subset=["gds", "stai_trait"])
    visits = v.groupby("PATNO").size()
    main = pd.read_csv(ROOT / "data" / "processed" / "main_visits.csv", dtype={"PATNO": str})
    return pd.DataFrame([(k, show(n)) for k, n in {
        "MRI (passed quality check)": len(mri), "Opal gait": len(opal), "Axivity": len(axivity),
        "MRI + Opal": len(mri & opal), "MRI + Axivity": len(mri & axivity),
        "Opal + Axivity": len(opal & axivity), "All three": len(every),
        "All three, with 2+ mood visits": sum(visits.get(p, 0) >= 2 for p in every),
        "All three, in the main analysis": len(every & set(main["PATNO"]))}.items()],
        columns=["prodromal people with", "n"])


def rises():
    rows = []
    for label, name in [("S1", "mood"), ("S3", "symptoms")]:
        d = pd.read_csv(OUT / f"predictions_{name}.csv", dtype={"PATNO": str})
        for target, size in RISES.items():
            now, y, p = d[target], d[f"{target}_next"], d[f"{target}_tabpfn"]
            up = (y - now) >= size
            for group, k in [(f"rise of {size}+", up), ("all other pairs", ~up)]:
                rows.append({"target": target, "set": label, "group": group,
                             "pairs": show(k.sum()), "people": show(d.loc[k, "PATNO"].nunique()),
                             "actual_change": (y - now)[k].mean(),
                             "predicted_change": (p - now)[k].mean(),
                             "mean_error": (p - y)[k].mean(),       # negative = too low
                             "MAE": (p - y)[k].abs().mean(),
                             "RMSE": np.sqrt(((p - y)[k] ** 2).mean())})
    return pd.DataFrame(rows).sort_values(["target", "group", "set"], ascending=[True, False, True])


if __name__ == "__main__":
    for name, table in [("overlap", overlap()), ("large_rises", rises().round(3))]:
        table.to_csv(OUT / f"{name}.csv", index=False)
        print(table.to_string(index=False), "\n")
