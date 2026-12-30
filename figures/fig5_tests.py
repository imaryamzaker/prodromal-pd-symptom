"""Figure 5: the four planned tests, as a percentage of the comparison RMSE.

Filled markers: main analysis. Empty markers: stricter date check.
"""
import pandas as pd

from style import OUT, WIDTH, need, plt, save

STEPS = [("S2 vs S1", "mood", "Add movement (S2 vs S1)"),
         ("S3 vs S2", "movement", "Add symptoms (S3 vs S2)")]
TARGETS = {"gds": "Depression", "stai_trait": "Anxiety"}


def main():
    rows = []
    for check, end in [("main", ""), ("stricter dates", "_strict")]:
        tests = pd.read_csv(need(OUT / f"confirmatory_tests{end}.csv"))
        for step, old, _ in STEPS:
            base = pd.read_csv(need(OUT / f"forecast_{old}{end}.csv"))
            for target in TARGETS:
                r = tests[(tests["test"] == step) & (tests["target"] == target)].iloc[0]
                rmse = base[(base["target"] == target) & (base["model"] == "tabpfn")]["RMSE"].iloc[0]
                rows.append({"check": check, "test": step, "target": target,
                             "percent": 100 * r["RMSE_gain"] / rmse, "low": 100 * r["gain_low"] / rmse,
                             "high": 100 * r["gain_high"] / rmse, "p_holm": r["p_holm"]})
    d = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    y, ticks, labels, heads = 0, [], [], []
    for step, _, name in STEPS:
        heads.append(len(ticks)); ticks.append(y); labels.append(name)
        y -= 1
        for target, label in TARGETS.items():
            ticks.append(y); labels.append(label)
            for check, shift, fill in [("main", 0.17, "black"), ("stricter dates", -0.17, "white")]:
                r = d[(d["check"] == check) & (d["test"] == step) & (d["target"] == target)].iloc[0]
                ax.plot([r["low"], r["high"]], [y + shift] * 2, color="black", lw=0.8)
                ax.plot(r["percent"], y + shift, "o", ms=4, mec="black", mew=0.8, mfc=fill,
                        label={"main": "Main analysis", "stricter dates": "Stricter date check"}[check]
                        if (step, target) == ("S2 vs S1", "gds") else None)
            y -= 1
        y -= 0.3
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(ticks, labels)
    for i in heads:
        ax.get_yticklabels()[i].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y + 0.6, 0.5)
    ax.set_xlabel("Reduction in RMSE (%), 95% interval")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               handletextpad=0.3, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.93))
    save(fig, "fig5_tests")
    d.to_csv(OUT / "tests_percent.csv", index=False)
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
