"""Figure 2: gait, home activity and brain structure against mood (Study 1).

Same models as the November preliminary_analysis.py: standardised linear
regression, adjusted for age, sex, education and MDS-UPDRS III, prodromal people
only. q-values correct for every test in the same data type, as in November.

Rows were chosen by name, not by result: the five laboratory measures asked for,
the three home measures closest to them, and every brain region in the November
analysis. Left and right brain regions are averaged to keep the figure to 14 rows,
so the MRI q-values are for these averages (6 regions x 3 mood scores).
"""
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t

from style import NOVEMBER, OUT, WIDTH, need, plt, save

COVARIATES = ["age_at_visit", "sex_male", "educ_years", "updrs3"]
MOODS = {"stai_trait": "Trait anxiety", "gds15": "Depression"}
GAIT = {"op_SP_U": "Usual walking speed", "op_SP_DT": "Dual-task walking speed",
        "op_LA_AMP_U": "Left arm swing", "op_RA_AMP_U": "Right arm swing",
        "op_TUG1_DUR": "Timed Up and Go duration"}
GAIT_ALL = [*GAIT, "op_ASYM_IND_U", "op_STR_CV_U", "op_CAD_U", "op_TUG1_TURNS_DUR", "op_SW_VEL_CL"]
HOME = {"ax_StepCount": "Daily steps", "ax_MeanSVMDaymg": "Overall daytime activity",
        "ax_StepVelocitycmsec": "Walking speed at home"}
HOME_ALL = [*HOME, "ax_PercentActiveDay", "ax_PercentSedentary", "ax_WakeTimeNightminutes",
            "ax_PercentActiveNight", "ax_TotalNapTimemin", "ax_NumWalkBoutsNight"]
MRI = {"Amygdala": "Amygdala volume", "Hippocampus": "Hippocampus volume",
       "rostralanteriorcingulate": "Rostral ant. cingulate", "caudalanteriorcingulate": "Caudal ant. cingulate",
       "medialorbitofrontal": "Medial orbitofrontal", "insula": "Insula"}


def effects(d, features):
    """Standardised effect, 95% interval, p and q of every feature on every mood score."""
    rows = []
    for mood in ["gds15", "stai_trait", "stai_state"]:
        for f in features:
            x = d[[mood, f, *COVARIATES]].dropna()
            z = ((x - x.mean()) / x.std()).to_numpy()
            a = np.column_stack([np.ones(len(z)), z[:, 1:]])
            b, *_ = np.linalg.lstsq(a, z[:, 0], rcond=None)
            df = len(z) - a.shape[1]
            se = np.sqrt(((z[:, 0] - a @ b) ** 2).sum() / df * np.linalg.inv(a.T @ a)[1, 1])
            half = t.ppf(0.975, df) * se
            rows.append({"mood": mood, "feature": f, "beta": b[1], "low": b[1] - half,
                         "high": b[1] + half, "p": 2 * t.sf(abs(b[1] / se), df), "n": len(x)})
    r = pd.DataFrame(rows)
    r["q"] = false_discovery_control(r["p"])
    return r


def load(name):
    d = pd.read_csv(need(NOVEMBER / name), low_memory=False)
    return d[d["cohort"] == "Prodromal"].copy()


def main():
    mri = load("aim1_mri_mood.csv")
    mri = mri[mri["mri_qc_pass"] == 1].copy()
    for r in MRI:
        if r in ("Amygdala", "Hippocampus"):     # as a share of head size
            mri[r] = (mri[f"aseg_Left_{r}"] + mri[f"aseg_Right_{r}"]) / 2 / mri["aseg_EstimatedTotalIntraCranialVol"]
        else:
            mri[r] = (mri[f"cth_lh_{r}"] + mri[f"cth_rh_{r}"]) / 2
    groups = [("Laboratory gait", GAIT, effects(load("aim2_opals_gait_mood.csv"), GAIT_ALL)),
              ("Home activity", HOME, effects(load("aim2_axivity_freeliving_mood.csv"), HOME_ALL)),
              ("MRI", MRI, effects(mri, list(MRI)))]

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.9), sharey=True, sharex=True)
    y, ticks, labels, heads, table = 0, [], [], [], []
    for group, names, r in groups:
        r = r[r["feature"].isin(names) & r["mood"].isin(MOODS)]
        n = f"{r['n'].min()}" if r["n"].min() == r["n"].max() else f"{r['n'].min()}–{r['n'].max()}"
        ticks.append(y); labels.append(f"{group} (n = {n})"); heads.append(len(labels) - 1)
        y -= 1
        for f, name in names.items():
            ticks.append(y); labels.append(name)
            for ax, mood in zip(axes, MOODS):
                e = r[(r["feature"] == f) & (r["mood"] == mood)].iloc[0]
                ax.plot([e["low"], e["high"]], [y, y], color="black", lw=0.8)
                ax.plot(e["beta"], y, "o", ms=4, mec="black", mew=0.8,
                        mfc="black" if e["q"] < 0.05 else "white")
                table.append({"group": group, "measure": name, "mood": MOODS[mood],
                              **e[["beta", "low", "high", "p", "q", "n"]]})
            y -= 1
        y -= 0.4
    for ax, title in zip(axes, MOODS.values()):
        ax.axvline(0, color="black", lw=0.6)
        ax.set_xlabel(title)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_ylim(y + 0.8, 0.6)
    axes[0].set_yticks(ticks, labels)
    for i in heads:
        axes[0].get_yticklabels()[i].set_fontweight("bold")
    fig.supxlabel("Standardised effect (95% interval)", fontsize=8, x=0.68, y=0.012)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    save(fig, "fig2_study1_effects")
    table = pd.DataFrame(table)
    table.to_csv(OUT / "study1_effects.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
