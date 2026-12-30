"""Step 7: which features drive the S3 TabPFN forecasts? (SHAP, for the course paper)

Explains 200 random visits. Each is explained by a model that was trained
without that person, using the first set of folds from step 3.

SHAP values are estimated by sampling: start from a random training visit, switch
its features one by one, in random order, to the values of the visit being
explained, and record how the forecast moves. This is repeated and averaged.

Run from the project folder:
    python src/07_shap.py --plan-agreed
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("step3", ROOT / "src" / "03_forecast_mood.py")
step3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step3)

TITLES = {"gds": "Depression (GDS-15)", "stai_trait": "Anxiety (STAI trait)"}
LABELS = {
    "gds": "Depression (GDS-15)", "stai_trait": "Trait anxiety (STAI)",
    "stai_state": "State anxiety (STAI)", "updrs2": "MDS-UPDRS II", "updrs3": "MDS-UPDRS III",
    "moca": "MoCA", "sleep": "Sleep problems", "fatigue": "Fatigue", "pain": "Pain",
    "constipation": "Constipation", "wave": "Visit number", "age": "Age", "male": "Male sex",
    "educ_years": "Years of education", "grp_rbd": "RBD group", "grp_smell": "Smell loss group",
    "grp_gene": "Gene carrier group", "antidepressant": "Antidepressant use",
    "anxiety_med": "Anxiety medicine use", "clonazepam": "Clonazepam use"}


def label(feature):
    if feature.endswith("_prev"):
        return LABELS[feature[:-5]] + ", last year"
    return LABELS[feature] + (", this year" if feature in step3.SETS["symptoms"] else "")


def shap_values(predict, x, background, rounds, rng, batch=20000):
    """SHAP value of every feature (columns) for every row of x, one array per round."""
    n, d = x.shape
    out = np.empty((rounds, n, d))
    for r in range(rounds):
        # Odd rounds repeat the last start and order backwards, which cuts the noise
        if r % 2 == 0:
            start = background[rng.integers(0, len(background), n)]
            order = rng.permuted(np.tile(np.arange(d), (n, 1)), axis=1)
        else:
            order = order[:, ::-1]
        place = np.argsort(order, axis=1)            # when each feature is switched
        steps = np.arange(d + 1)[None, :, None]
        rows = np.where(place[:, None, :] < steps, x[:, None, :], start[:, None, :]).reshape(-1, d)
        f = np.concatenate([predict(rows[i:i + batch]) for i in range(0, len(rows), batch)])
        np.put_along_axis(out[r], order, np.diff(f.reshape(n, d + 1), axis=1), axis=1)
    return out


def figure(table, target, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = table.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(top["label"], top["mean_abs_shap"], height=0.55, color="black")
    for i, v in enumerate(top["mean_abs_shap"]):
        ax.text(v + 0.012 * top["mean_abs_shap"].max(), i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlabel("Mean absolute SHAP value (points on the scale)")
    ax.set_title(f"{TITLES[target]} next year", loc="left", fontsize=11)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.12 * top["mean_abs_shap"].max())
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data" / "processed" / "main_visits.csv")
    ap.add_argument("--out", default=ROOT / "outputs")
    ap.add_argument("--visits", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--model", default="tabpfn")
    ap.add_argument("--plan-agreed", action="store_true")
    args = ap.parse_args()
    if not args.plan_agreed:
        raise SystemExit("This looks at real mood-movement links. Agree the analysis "
                         "plan first, then add --plan-agreed.")

    df = pd.read_csv(args.data, dtype={"PATNO": str}, parse_dates=["date", *step3.DATES])
    scores = step3.SETS["symptoms"]
    pairs = step3.apply_date_rules(step3.make_pairs(df, scores))
    features = step3.BACKGROUND + scores + [f"{s}_prev" for s in scores]
    x, fold = pairs[features].to_numpy(float), step3.make_folds(pairs, 1)["fold_0"].to_numpy()
    pick = np.random.default_rng(0).choice(len(x), args.visits, replace=False)
    figures = Path(args.out) / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    for target in step3.TARGETS:
        y, rng = pairs[f"{target}_next"].to_numpy(float), np.random.default_rng(1)
        values = np.empty((args.rounds, args.visits, len(features)))
        for k in np.unique(fold[pick]):
            train, here = fold != k, fold[pick] == k
            m = step3.get_model(args.model, 0)
            if args.model == "tabpfn":     # same model, but remembers the training data
                m.set_params(fit_mode="fit_with_cache")
            m.fit(pd.DataFrame(x[train], columns=features), y[train])

            def predict(rows):
                return np.asarray(m.predict(pd.DataFrame(rows, columns=features))).ravel()
            values[:, here] = shap_values(predict, x[pick][here], x[train], args.rounds, rng)
        shap = values.mean(0)
        half = [np.abs(values[h::4].mean(0) + values[h + 1::4].mean(0)).mean(0) / 2 for h in (0, 2)]
        table = pd.DataFrame({
            "feature": features, "label": [label(f) for f in features],
            "mean_abs_shap": np.abs(shap).mean(0), "first_half": half[0], "second_half": half[1],
            # + means higher values push the forecast up
            "direction": [spearmanr(x[pick, j], shap[:, j], nan_policy="omit")[0]
                          if np.nanstd(x[pick, j]) > 0 else np.nan for j in range(len(features))]})
        table = table.sort_values("mean_abs_shap", ascending=False)
        table.round(4).to_csv(Path(args.out) / f"shap_{target}.csv", index=False)
        figure(table, target, figures / f"shap_{target}.png")
        print(f"\n{TITLES[target]}: {args.visits} held-out visits, {args.rounds} rounds")
        print(table.head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
