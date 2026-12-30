"""Check step 4 on made-up data. No real data is read.

Each made-up study has 2,059 people and goes through the real fold, model and test
code, with ridge in place of TabPFN and 2 repeats instead of 5, to be fast.
If the added features are noise, a gain should rarely be significant. If they
truly help, the gain should be found.

Run from the project folder:  python tests/check_compare_sets.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import importlib.util
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
STUDIES = {0.0: 160, 0.05: 20, 0.10: 20}   # true effect: number of made-up studies


def load(name):
    spec = importlib.util.spec_from_file_location(name[3:-3], SRC / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step3, step4 = load("03_forecast_mood.py"), load("04_compare_sets.py")


def study(job):
    seed, effect = job
    rng = np.random.default_rng(seed)
    visits = rng.choice([1, 2, 3, 4], 2059, p=[0.35, 0.3, 0.2, 0.15])
    who = np.repeat(np.arange(2059), visits)
    n = len(who)
    d = pd.DataFrame({"PATNO": who.astype(str), "wave": np.concatenate([np.arange(v) for v in visits])})
    extra = {"movement": ["m0", "m1"], "symptoms": ["s0", "s1", "s2", "s3", "s4"]}
    for c in sum(extra.values(), []):      # partly stable within a person
        d[c] = 0.8 * rng.standard_normal(2059)[who] + 0.6 * rng.standard_normal(n)
    features, used = {}, []
    for t in step3.TARGETS:
        d[t] = 0.85 * rng.standard_normal(2059)[who] + 0.5 * rng.standard_normal(n)
        d[f"{t}_next"] = (0.75 * d[t] + effect * (d["m0"] + d["s0"])
                          + 0.35 * rng.standard_normal(2059)[who] + 0.5 * rng.standard_normal(n))
        used.append(t)
    features["mood"] = used
    features["movement"] = features["mood"] + extra["movement"]
    features["symptoms"] = features["movement"] + extra["symptoms"]
    folds = step3.make_folds(d, 2)
    preds = {}
    for name, cols in features.items():
        preds[name] = pd.concat([d[["PATNO", "wave", *[f"{t}_next" for t in step3.TARGETS]]], folds], axis=1)
        for t in step3.TARGETS:
            preds[name][f"{t}_ridge"] = step3.cross_validate(d, cols, t, "ridge", folds)[0]
    table = step4.compare(preds, model="ridge", reps=2000)
    up = table["RMSE_gain"] > 0
    return {"true_effect": effect, "mean_gain": table["RMSE_gain"].mean(),
            "gain_found_per_test": (table["significant"] & up).mean(),
            "any_significant_gain": (table["significant"] & up).any(),
            "any_significant_loss": (table["significant"] & ~up).any()}


if __name__ == "__main__":
    jobs = [(1000 * i + s, e) for i, (e, k) in enumerate(STUDIES.items()) for s in range(k)]
    with ProcessPoolExecutor(7) as pool:
        rows = list(pool.map(study, jobs, chunksize=2))
    print("Four tests per made-up study, Holm-corrected at 0.05. Studies per effect:", STUDIES)
    print(pd.DataFrame(rows).groupby("true_effect").mean().round(4).to_string())
    print("Holm example (expect 0.04 0.06 0.06 0.5):", step4.holm([0.01, 0.02, 0.03, 0.5]).round(3))
