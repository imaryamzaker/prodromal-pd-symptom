"""Figure 4: the ten features that move the S3 TabPFN forecasts most (SHAP).

Reads the tables made by src/07_shap.py (held-out people only).
"""
import pandas as pd

from style import OUT, WIDTH, need, plt, save

PANELS = {"gds": "GDS-15 next year", "stai_trait": "STAI trait next year"}


def main():
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.4))
    for ax, (target, name) in zip(axes, PANELS.items()):
        top = pd.read_csv(need(OUT / f"shap_{target}.csv")).head(10)
        ax.barh(top["label"], top["mean_abs_shap"], height=0.55, color="black")
        for i, v in enumerate(top["mean_abs_shap"]):
            ax.text(v + 0.015 * top["mean_abs_shap"].max(), i, f"{v:.2f}", va="center", fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.15 * top["mean_abs_shap"].max())
        ax.tick_params(axis="y", length=0)
        ax.text(0.97, 0.05, name, transform=ax.transAxes, fontsize=8, ha="right")
        ax.set_xlabel("Mean absolute SHAP value (points)")
        print(f"\n{name}\n{top[['label', 'mean_abs_shap', 'direction']].round(3).to_string(index=False)}")
    fig.tight_layout(pad=0.4, h_pad=1.0)
    fig.align_ylabels()
    save(fig, "fig4_shap")


if __name__ == "__main__":
    main()
