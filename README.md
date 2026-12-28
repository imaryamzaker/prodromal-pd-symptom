# PPMI paper 2: symptoms before Parkinson's

Which symptoms come first in prodromal Parkinson's disease, and which ones link mood to movement?

## Set up (once)

1. Open this folder in VS Code: File > Open Folder.
2. Open a terminal (Terminal > New Terminal) and create an environment.

   Windows:

       python -m venv .venv
       .venv\Scripts\activate
       pip install -r requirements.txt

   Mac or Linux:

       python3 -m venv .venv
       source .venv/bin/activate
       pip install -r requirements.txt

3. Copy these 13 PPMI files into `data/raw/`. Keep their original names, one copy of each:

   Participant_Status, Demographics, Socio-Economics, Age_at_visit,
   Geriatric_Depression_Scale__Short_Version_ (not the Online one),
   State-Trait_Anxiety_Inventory_for_Adults,
   MDS-UPDRS_Part_I_Patient_Questionnaire,
   MDS_UPDRS_Part_II__Patient_Questionnaire, MDS-UPDRS_Part_III,
   Montreal_Cognitive_Assessment__MoCA_, Clinical_Diagnosis,
   LEDD_Concomitant_Medication_Log, Concomitant_Medication_Log

## Run

| Step | Command | What it does |
| --- | --- | --- |
| 1 | `python src/01_build_dataset.py` | Builds one clean table, one row per person per visit |
| 2 | `python src/02_power_simulation.py` | Shows how small an effect we can detect (several minutes) |

Step 1 should print `2123 1448 636` with the 28 December 2026 download.

## Files made by step 1 (in `data/processed/`)

- `all_visits.csv`: every enrolled prodromal visit, with `after_pd` marking visits after diagnosis or PD medication
- `main_visits.csv`: the main analysis set (at least two complete visits)

## Rules

- Never upload `data/` to GitHub. `.gitignore` blocks it, but check before you push.
- Don't fit mood against movement on real data until the analysis plan is agreed.

## To confirm

- `NEWDIAG = 1` is treated as Parkinson's. Check this in the PPMI Code List.

## Still to write

- Step 3: symptom network (R, package `psychonetrics`)
- Step 4: two-way forecasting (Python: ridge, CatBoost, TabPFN, TabICL)
- Step 5: figures and tables for the paper
