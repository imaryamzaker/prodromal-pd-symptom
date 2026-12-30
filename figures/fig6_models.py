"""Figure 6: forecast error of every model with each feature set (main analysis)."""
import pandas as pd

from style import OUT, WIDTH, need, plt, save

SETS = [("mood", "S1", "o", "white"), ("movement", "S2", "s", "0.0"), ("symptoms", "S3", "^", "white")]
MODELS = {"last_year": "Last year", "ridge": "Ridge", "catboost": "CatBoost", "tabpfn": "TabPFN"}
PANELS = {"gds": "GDS-15", "stai_trait": "STAI trait"}


def main():
    d = pd.concat([pd.read_csv(need(OUT / f"forecast_{name}.csv")).assign(set=label)
                   for name, label, *_ in SETS])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), sharey=True)
    for ax, (target, name) in zip(axes, PANELS.items()):
        for i, model in enumerate(MODELS):
            for k, (_, label, marker, fill) in enumerate(SETS):
                v = d[(d["target"] == target) & (d["model"] == model) & (d["set"] == label)]["RMSE"].iloc[0]
                if model == "last_year":            # uses no features, so one value
                    if k == 0:
                        ax.plot(v, i, "D", ms=4, mec="black", mew=0.8, mfc="black")
                    continue
                ax.plot(v, i + (k - 1) * 0.24, marker, ms=4, mec="black", mew=0.8, mfc=fill,
                        label=label if (model, target) == ("ridge", "gds") else None)
        ax.set_yticks(range(len(MODELS)), MODELS.values())
        ax.set_ylim(len(MODELS) - 0.5, -0.5)
        ax.set_xlabel(f"RMSE, {name} (points)")
        ax.margins(x=0.1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               handletextpad=0.1, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.9, rect=(0, 0, 1, 0.92))
    save(fig, "fig6_models")
    print(d[d["model"].isin(MODELS)].pivot(index=["target", "model"], columns="set", values="RMSE").to_string())


if __name__ == "__main__":
    main()
