# Multimodal Markers and Forecasting of Mood in Prodromal Parkinson's Disease


## About

Depression and anxiety can appear years before Parkinson's disease is diagnosed. This project uses data from the Parkinson's Progression Markers Initiative (PPMI) to ask two questions about people in this early (prodromal) stage:

1. **Study 1 (exploratory):** Are walking, home activity and brain MRI measures related to depression and anxiety at about the same time?
2. **Study 2 (forecasting):** Do movement and other symptoms improve a one-year forecast of depression and anxiety, beyond past mood scores?

## Methods

- **Mood scores:** GDS-15 (depression) and STAI trait (anxiety)
- **Study 1:** linear models adjusted for age, sex, education and motor severity, with FDR correction
- **Study 2:** TabPFN compared with ridge regression, CatBoost and two simple baselines, on 4,315 yearly pairs from 2,059 people
- **Validation:** 5-fold cross-validation repeated 5 times, with all visits from one person in the same fold
- **Tests:** four planned comparisons, using a bootstrap by person and Holm correction

## Main findings

- Slower walking was associated with higher anxiety. Limbic MRI measures were not significantly associated with mood.
- Past mood was the main source of information about mood one year later.
- Movement and other symptoms did not significantly improve the forecasts.
- The models missed almost all large increases in symptoms, so they are not suitable for clinical use.

## Code

| Script | What it does |
| --- | --- |
| `src/01_build_dataset.py` | Builds one clean table from the PPMI files |
| `src/02_power_simulation.py` | Estimates which effect sizes the sample can detect |
| `src/03_forecast_mood.py` | Trains the models and saves the forecasts |
| `src/04_compare_sets.py` | Runs the four planned comparisons |
| `src/05_late_enrolment.py` | Tests the models on the people who enrolled last |
| `src/08_mri_icv.py` | Checks the MRI results with head size as a covariate |
| `src/09_s4_scales.py` | Tests the exploratory autonomic, sleepiness and smell scales |
| `src/10_study1_all_tests.py` | Lists every gait and home-activity result from Study 1 |

## Data

PPMI data are **not included**, because the data use agreement does not allow sharing them. Researchers can apply for access at [www.ppmi-info.org](https://www.ppmi-info.org).
