"""Step 1: turn the raw PPMI files into one clean table.

Each row is one person at one yearly visit (baseline, year 1, 2, 3, 4).
Run from the project folder:  python src/01_build_dataset.py
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WAVES = {"BL": 0, "V04": 1, "V06": 2, "V08": 3, "V10": 4}
NODES = ["gds", "stai_trait", "updrs2", "updrs3", "moca",
         "sleep", "fatigue", "pain", "constipation"]
NOT_ENROLLED = ["Screen Failed", "Excluded", "Screened", "Pending",
                "Declined", "Screen Scheduled"]
PD_CODE = 1  # NEWDIAG: Parkinson's. TODO: confirm with the PPMI Code List.

# Questions where "yes" / a high score means feeling WELL, so they are flipped
GDS_FLIP = ["GDSSATIS", "GDSGSPIR", "GDSHAPPY", "GDSALIVE", "GDSENRGY"]
STAI_FLIP = [1, 2, 5, 8, 10, 11, 15, 16, 19, 20,
             21, 23, 26, 27, 30, 33, 34, 36, 39]

ANTIDEPRESSANT = (
    r"sertral|zoloft|fluoxet|prozac|citalop|lexapro|celexa|cipralex|paroxet|"
    r"paxil|seroxat|fluvox|venlaf|effexor|duloxet|cymbalta|desvenl|pristiq|"
    r"bupropi|wellbut|mirtaz|remeron|trazod|trazad|desyrel|vortiox|trintel|"
    r"vilazod|viibryd|amitrip|elavil|nortrip|pamelor|imipram|doxepin|silenor|"
    r"clomip|levomiln|milnacip|agomelat|tianept|auvelity")
CLONAZEPAM = r"clona[sz]epam|clonezapam|clonazepan|klonopin|rivotril"
ANXIETY_MED = (
    r"lorazep|ativan|alprazol|xanax|diazepam|valium|buspir|buspar|hydroxyz|"
    r"hydroxyiz|hydroxicin|atarax|vistaril|temazep|bromazep|oxazep|"
    r"chlordiaz|clorazep|lormetaz")


def load(folder, name):
    """Find a PPMI file by name, whatever its download date."""
    pattern = re.compile(
        rf"^(?:[0-9a-f]{{8}}-)?{re.escape(name)}_\d{{2}}[A-Za-z]{{3}}\d{{4}}\.csv$")
    hits = [f for f in Path(folder).glob("*.csv") if pattern.match(f.name)]
    if len(hits) != 1:
        raise SystemExit(f"Expected 1 file for '{name}' in {folder}, "
                         f"found {len(hits)}: {[f.name for f in hits]}")
    return pd.read_csv(hits[0], low_memory=False, dtype={"PATNO": str})


def month(series):
    return pd.to_datetime(series, format="%m/%Y", errors="coerce")


def one_per_visit(df, cols):
    """One row per person and visit, with the month the score was taken."""
    when = f"date_{cols[0]}"
    return (df.dropna(subset=cols).assign(**{when: month(df["INFODT"])})
              .sort_values(["PATNO", "EVENT_ID"], kind="stable")
              .drop_duplicates(["PATNO", "EVENT_ID"])[["PATNO", "EVENT_ID", *cols, when]])


def build(folder):
    # --- mood -------------------------------------------------------------
    gds = load(folder, "Geriatric_Depression_Scale__Short_Version_")
    items = [c for c in gds if c.startswith("GDS")]
    score = gds[items].copy()
    score[GDS_FLIP] = 1 - score[GDS_FLIP]
    gds["gds"] = score.sum(axis=1, min_count=15)

    stai = load(folder, "State-Trait_Anxiety_Inventory_for_Adults")
    score = stai[[f"STAIAD{i}" for i in range(1, 41)]].copy()
    for i in STAI_FLIP:
        score[f"STAIAD{i}"] = 5 - score[f"STAIAD{i}"]
    stai["stai_state"] = score.iloc[:, :20].sum(axis=1, min_count=20)
    stai["stai_trait"] = score.iloc[:, 20:].sum(axis=1, min_count=20)

    # --- movement ---------------------------------------------------------
    u2 = load(folder, "MDS_UPDRS_Part_II__Patient_Questionnaire")
    u2["updrs2"] = pd.to_numeric(u2["NP2PTOT"], errors="coerce")
    u3 = load(folder, "MDS-UPDRS_Part_III")
    u3["updrs3"] = pd.to_numeric(u3["NP3TOT"], errors="coerce")
    # Prefer the exam without medication if a visit has two exams
    u3 = u3.assign(on=(u3["PDSTATE"] == "ON")).sort_values("on", kind="stable")

    # --- other symptoms (single questions, 0-4) ---------------------------
    u1 = load(folder, "MDS-UPDRS_Part_I_Patient_Questionnaire")
    names = {"NP1SLPN": "sleep", "NP1FATG": "fatigue",
             "NP1PAIN": "pain", "NP1CNST": "constipation"}
    for old, new in names.items():
        value = pd.to_numeric(u1[old], errors="coerce")
        u1[new] = value.where(value.between(0, 4))

    # --- cognition: use the screening MoCA if baseline has none -----------
    moca = load(folder, "Montreal_Cognitive_Assessment__MoCA_")
    moca["moca"] = pd.to_numeric(moca["MCATOT"], errors="coerce")
    screening = moca[moca["EVENT_ID"] == "SC"].assign(EVENT_ID="BL")
    moca = pd.concat([moca[moca["EVENT_ID"] != "SC"], screening])

    # --- join by person and visit -----------------------------------------
    df = one_per_visit(gds, ["gds"]).merge(
        gds.drop_duplicates(["PATNO", "EVENT_ID"])[["PATNO", "EVENT_ID", "INFODT"]],
        on=["PATNO", "EVENT_ID"])
    for table, cols in [(stai, ["stai_state", "stai_trait"]), (u2, ["updrs2"]),
                        (u3, ["updrs3"]), (moca, ["moca"])]:
        df = df.merge(one_per_visit(table, cols), on=["PATNO", "EVENT_ID"], how="outer")
    for col in names.values():
        df = df.merge(one_per_visit(u1, [col]), on=["PATNO", "EVENT_ID"], how="left")
    df["date"] = month(df["INFODT"])

    # --- enrolled prodromal participants only -----------------------------
    status = load(folder, "Participant_Status")
    keep = status[(status["COHORT_DEFINITION"] == "Prodromal")
                  & ~status["ENROLL_STATUS"].isin(NOT_ENROLLED)].copy()
    keep["grp_rbd"] = (keep["ENRLRBD"] == 1).astype(int)
    keep["grp_smell"] = (keep["ENRLHPSM"] == 1).astype(int)
    keep["grp_gene"] = (keep[["ENRLLRRK2", "ENRLSNCA", "ENRLGBA"]] == 1).any(axis=1).astype(int)
    df = df[df["EVENT_ID"].isin(WAVES)].merge(
        keep[["PATNO", "ENROLL_DATE", "ENROLL_AGE", "grp_rbd", "grp_smell", "grp_gene"]],
        on="PATNO")
    df["wave"] = df["EVENT_ID"].map(WAVES)

    # --- remove visits after a PD diagnosis or PD medication --------------
    dx = load(folder, "Clinical_Diagnosis")
    dx = dx[dx["NEWDIAG"] == PD_CODE].copy()
    dx["when"] = month(dx["DIAGDT"].fillna(dx["INFODT"]))
    df["pd_date"] = df["PATNO"].map(dx.groupby("PATNO")["when"].min())
    ledd = load(folder, "LEDD_Concomitant_Medication_Log")
    ledd["when"] = month(ledd["STARTDT"])
    df["pd_med_date"] = df["PATNO"].map(ledd.groupby("PATNO")["when"].min())
    df["after_pd"] = (df["pd_date"] <= df["date"]) | (df["pd_med_date"] <= df["date"])

    # --- background -------------------------------------------------------
    sex = load(folder, "Demographics").drop_duplicates("PATNO").set_index("PATNO")["SEX"]
    df["male"] = df["PATNO"].map(sex)
    edu = load(folder, "Socio-Economics")
    edu["EDUCYRS"] = pd.to_numeric(edu["EDUCYRS"], errors="coerce")
    edu = edu.dropna(subset=["EDUCYRS"]).drop_duplicates("PATNO").set_index("PATNO")["EDUCYRS"]
    df["educ_years"] = df["PATNO"].map(edu)
    age = load(folder, "Age_at_visit").drop_duplicates(["PATNO", "EVENT_ID"])
    df = df.merge(age, on=["PATNO", "EVENT_ID"], how="left")
    df["age"] = df["AGE_AT_VISIT"].fillna(df["ENROLL_AGE"] + df["wave"])

    # --- medicines being taken on the visit date --------------------------
    med = load(folder, "Concomitant_Medication_Log")
    text = (med["CMTRT"].fillna("") + " " + med["WHODRUG"].fillna("")).str.lower()
    med["start"], med["stop"] = month(med["STARTDT"]), month(med["STOPDT"])
    for col, words in [("antidepressant", ANTIDEPRESSANT), ("clonazepam", CLONAZEPAM),
                       ("anxiety_med", ANXIETY_MED)]:
        use = med.loc[text.str.contains(words), ["PATNO", "start", "stop"]]
        use = df[["PATNO", "wave", "date"]].merge(use, on="PATNO")
        active = use[(use["start"].isna() | (use["start"] <= use["date"]))
                     & (use["stop"].isna() | (use["stop"] >= use["date"]))]
        on = set(zip(active["PATNO"], active["wave"]))
        df[col] = [int(k in on) for k in zip(df["PATNO"], df["wave"])]

    cols = ["PATNO", "wave", "date", *NODES, "stai_state", "age", "male", "educ_years",
            "grp_rbd", "grp_smell", "grp_gene", "antidepressant", "anxiety_med",
            "clonazepam", "after_pd", "pd_date", "ENROLL_DATE",
            *[c for c in df if c.startswith("date_")]]    # when each score was taken
    df = df[cols].sort_values(["PATNO", "wave"]).reset_index(drop=True)
    assert not df.duplicated(["PATNO", "wave"]).any(), "a person has two rows for one visit"
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=ROOT / "data" / "raw")
    ap.add_argument("--out", default=ROOT / "data" / "processed")
    args = ap.parse_args()

    df = build(args.raw)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(args.out) / "all_visits.csv", index=False)

    main_set = df[~df["after_pd"]].dropna(subset=NODES)
    n = main_set.groupby("PATNO")["wave"].transform("size")
    main_set = main_set[n >= 2]
    main_set.to_csv(Path(args.out) / "main_visits.csv", index=False)

    size = main_set.groupby("PATNO").size()
    print("People with at least 2 / 3 / 4 complete visits:",
          *(int((size >= k).sum()) for k in (2, 3, 4)))
    print("Expected with the 28 Dec 2026 download: 2129 1476 812")
    print("Visits:", len(main_set))
    print("Missing covariates:", main_set[["age", "male", "educ_years"]].isna().sum().to_dict())


if __name__ == "__main__":
    main()
