"""Study 1 check: amygdala and hippocampus models with intracranial volume as a covariate.

Same people, covariates and tests as the November preliminary_analysis.py. November
used each volume divided by estimated total intracranial volume (ICV). Two versions:
  A  the November model (volume / ICV) with ICV added as a covariate
  B  raw volume with ICV as a covariate (no dividing)
Cortical thickness models are not changed. FDR covers all MRI tests, as before.
Prints summary numbers only.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t

ROOT = Path(__file__).resolve().parents[1]
ICV = "aseg_EstimatedTotalIntraCranialVol"
COVARIATES = ["age_at_visit", "sex_male", "educ_years", "updrs3"]
MOODS = ["gds15", "stai_trait", "stai_state"]
VOLUMES = ["Amygdala", "Hippocampus"]
CORTEX = ["rostralanteriorcingulate", "caudalanteriorcingulate", "medialorbitofrontal", "insula"]


def fit(d, mood, feature, covariates):
    x = d[[mood, feature, *covariates]].dropna()
    z = ((x - x.mean()) / x.std()).to_numpy()
    a = np.column_stack([np.ones(len(z)), z[:, 1:]])
    b = np.linalg.lstsq(a, z[:, 0], rcond=None)[0]
    df = len(z) - a.shape[1]
    inv = np.linalg.inv(a.T @ a)
    se = np.sqrt(((z[:, 0] - a @ b) ** 2).sum() / df * inv[1, 1])
    half = t.ppf(0.975, df) * se
    return {"beta": b[1], "low": b[1] - half, "high": b[1] + half,
            "p": 2 * t.sf(abs(b[1] / se), df), "n": len(x), "vif": inv[1, 1] * (len(z) - 1)}


def run(d, volumes, cortex, suffix, extra):
    rows = [{"mood": m, "feature": f, "volume": f in volumes,
             **fit(d, m, f + suffix if f in volumes else f, COVARIATES + (extra if f in volumes else []))}
            for m in MOODS for f in [*volumes, *cortex]]
    r = pd.DataFrame(rows)
    r["q"] = false_discovery_control(r["p"])
    return r


def main():
    d = pd.read_csv(ROOT / "data/raw/november/aim1_mri_mood.csv", low_memory=False)
    if ICV not in d:
        raise SystemExit("No intracranial volume in the file.")
    d = d[(d["cohort"] == "Prodromal") & (d["mri_qc_pass"] == 1)].copy()
    print(f"people {len(d)}, ICV missing {d[ICV].isna().sum()}, ICV zero or less {(d[ICV] <= 0).sum()}")
    sides = [f"{s}_{r}" for s in ["Left", "Right"] for r in VOLUMES]
    for r in VOLUMES:
        d[r] = (d[f"aseg_Left_{r}"] + d[f"aseg_Right_{r}"]) / 2
    for s in sides:
        d[s] = d[f"aseg_{s}"]
    for f in [*sides, *VOLUMES]:
        d[f + "_ratio"] = d[f] / d[ICV]
    for r in CORTEX:
        d[r] = (d[f"cth_lh_{r}"] + d[f"cth_rh_{r}"]) / 2
    families = {"left and right separate (November)": (sides, [f"cth_{h}_{r}" for h in ["lh", "rh"] for r in CORTEX]),
                "left-right average (Figure 2)": (VOLUMES, CORTEX)}
    out = []
    for name, (vol, cor) in families.items():
        for version, suffix, extra in [("old", "_ratio", []), ("A", "_ratio", [ICV]), ("B", "", [ICV])]:
            r = run(d, vol, cor, suffix, extra)
            v, c = r[r["volume"]], r[~r["volume"]]
            print(f"\n{name}, {version}: {len(r)} tests ({len(v)} volume, {len(c)} thickness); "
                  f"q < 0.05: volume {(v['q'] < .05).sum()}, thickness {(c['q'] < .05).sum()}; "
                  f"smallest thickness q {c['q'].min():.3f}")
            print(v.drop(columns="volume").round(3).to_string(index=False))
            out.append(r.assign(family=name, version=version))
    pd.concat(out).to_csv(ROOT / "outputs/study1_icv.csv", index=False)


if __name__ == "__main__":
    main()
