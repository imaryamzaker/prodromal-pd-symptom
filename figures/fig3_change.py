"""Figure 3: actual against predicted change in the next year (S1, TabPFN).

People are grouped into bins by their actual change. Bins with fewer than 5
people are merged with the next bin towards zero.
"""
import numpy as np
import pandas as pd

from style import OUT, WIDTH, need, plt, save

# Lower edge of every bin after the first; changes are whole points
PANELS = {"gds": ("GDS-15", [-5, -3, -1, 0, 1, 2, 4, 6]),
          "stai_trait": ("STAI trait", [-20, -15, -10, -5, 0, 1, 6, 11, 16, 21])}


def bins(d, target, edges):
    actual = d[f"{target}_next"] - d[target]
    predicted = d[f"{target}_tabpfn"] - d[target]
    code = np.digitize(actual, edges)
    middle = int(np.digitize(0, edges))
    people = lambda k: d.loc[code == k, "PATNO"].nunique()
    for k in range(middle):                       # from each end towards zero
        if people(k) < 5:
            code[code == k] = k + 1
    for k in range(len(edges), middle, -1):
        if people(k) < 5:
            code[code == k] = k - 1
    g = pd.DataFrame({"bin": code, "actual": actual, "predicted": predicted, "person": d["PATNO"]})
    g = g.groupby("bin").agg(mean_actual=("actual", "mean"), mean_predicted=("predicted", "mean"),
                             pairs=("actual", "size"), people=("person", "nunique")).reset_index()
    names, k = [], g["bin"].tolist()              # outer bins are open-ended
    for i in range(len(k)):
        if i == 0:
            names.append(f"{edges[k[1] - 1] - 1} or less")
        elif i == len(k) - 1:
            names.append(f"{edges[k[i - 1]]} or more")
        else:
            lo, hi = edges[k[i - 1]], edges[k[i + 1] - 1] - 1
            names.append(f"{lo}" if lo == hi else f"{lo} to {hi}")
    g["bin"] = names
    return g


def main():
    d = pd.read_csv(need(OUT / "predictions_mood.csv"), dtype={"PATNO": str})
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.6))
    for ax, (target, (name, edges)) in zip(axes, PANELS.items()):
        b = bins(d, target, edges)
        lo, hi = b["mean_actual"].min(), b["mean_actual"].max()
        pad = 0.08 * (hi - lo)
        ax.plot([lo, hi], [lo, hi], color="black", lw=0.8)
        ax.text(hi, hi, "Perfect\nprediction", fontsize=7, ha="right", va="top",
                transform=ax.transData + plt.matplotlib.transforms.ScaledTranslation(-0.32, 0.02, fig.dpi_scale_trans))
        ax.plot(b["mean_actual"], b["mean_predicted"], "o-", color="black", ms=4)
        ax.axhline(0, color="black", lw=0.4)
        floor = lo - 0.22 * (hi - lo)
        for i, r in b.iterrows():                 # two rows, so the counts do not touch
            ax.text(r["mean_actual"], floor + (i % 2) * 0.09 * (hi - lo), f"{r['pairs']:.0f}",
                    fontsize=7, ha="center", va="center")
        ax.set_yticks([v for v in ax.get_yticks() if lo - pad <= v <= hi + pad])
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(floor - pad, hi + pad)
        ax.text(0.03, 0.98, name, transform=ax.transAxes, fontsize=8, va="top")
        ax.set_xlabel(f"Actual change in {name} (points)")
        ax.set_ylabel("Mean predicted change")
        print(f"\n{name}\n{b.round(2).to_string(index=False)}")
        b.to_csv(OUT / f"change_bins_{target}.csv", index=False)
    fig.tight_layout(pad=0.4, h_pad=1.0)
    save(fig, "fig3_change")


if __name__ == "__main__":
    main()
