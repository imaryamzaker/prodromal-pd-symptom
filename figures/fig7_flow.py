"""Figure 7: people and visits left after each selection step.

Every count is worked out again with the functions and rules in src/.
"""
import importlib.util

import pandas as pd

from style import OUT, ROOT, WIDTH, need, plt, save


def load(name):
    spec = importlib.util.spec_from_file_location(name[:2], ROOT / "src" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def counts():
    step1, step3 = load("01_build_dataset.py"), load("03_forecast_mood.py")
    folder = ROOT / "data" / "processed"
    status = step1.load(ROOT / "data" / "raw", "Participant_Status")
    status = status[status["COHORT_DEFINITION"] == "Prodromal"]
    enrolled = status[~status["ENROLL_STATUS"].isin(step1.NOT_ENROLLED)]
    v = pd.read_csv(need(folder / "all_visits.csv"), dtype={"PATNO": str})
    before = v[~v["after_pd"]]
    complete = before.dropna(subset=step1.NODES)
    main = pd.read_csv(need(folder / "main_visits.csv"), dtype={"PATNO": str},
                       parse_dates=["date", *step3.DATES])
    twice = complete[complete.groupby("PATNO")["wave"].transform("size") >= 2]
    assert len(twice) == len(main), "main_visits.csv is out of date"
    pairs = step3.make_pairs(main, step3.MOOD)
    kept = step3.apply_date_rules(pairs)
    rows = [("Prodromal participants in PPMI", status, None),
            ("Enrolled", enrolled, None),
            ("At least one yearly visit, baseline to year 4", v, "visits"),
            ("Before any PD diagnosis or PD medication", before, "visits"),
            ("All nine symptom scores complete", complete, "visits"),
            ("At least two complete visits", twice, "visits"),
            ("Two complete visits one year apart", pairs, "pairs"),
            ("Dates pass the plan's rules", kept, "pairs")]
    return pd.DataFrame([{"step": s, "people": t["PATNO"].nunique(),
                          "rows": len(t) if unit else None, "unit": unit} for s, t, unit in rows])


def main():
    d = counts()
    fig, ax = plt.subplots(figsize=(WIDTH, 4.6))
    height, gap = 0.7, 0.35
    for i, r in d.iterrows():
        top = -i * (height + gap)
        ax.add_patch(plt.Rectangle((0, top - height), 1, height, fill=False, ec="black", lw=0.8))
        n = f"{r['people']:,} people" + (f", {r['rows']:,.0f} {r['unit']}" if pd.notna(r["rows"]) else "")
        ax.text(0.5, top - 0.32 * height, r["step"], ha="center", va="center", fontsize=8)
        ax.text(0.5, top - 0.70 * height, n, ha="center", va="center", fontsize=8, fontweight="bold")
        if i:
            ax.annotate("", (0.5, top), (0.5, top + gap),
                        arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 0.8,
                                    "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(top - height - 0.05, 0.05)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    save(fig, "fig7_flow")
    d.to_csv(OUT / "flow_counts.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
