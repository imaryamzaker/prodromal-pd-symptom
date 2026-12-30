"""Study 1: every gait and home-activity result, including those not in Figure 2.

Calls the unchanged models from figures/fig2_study1_effects.py: prodromal people,
standardised linear regression adjusted for age, sex, education and MDS-UPDRS III.
q-values cover 30 laboratory gait tests and 27 home-activity tests, as in November.

Run from the project folder:  python src/10_study1_all_tests.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
from fig2_study1_effects import GAIT, GAIT_ALL, HOME, HOME_ALL, effects, load  # noqa: E402


def main():
    parts = []
    for group, name, features, shown in [
            ("Laboratory gait", "aim2_opals_gait_mood.csv", GAIT_ALL, GAIT),
            ("Home activity", "aim2_axivity_freeliving_mood.csv", HOME_ALL, HOME)]:
        r = effects(load(name), features)
        r.insert(0, "group", group)
        r["in_figure_2"] = r["feature"].isin(shown) & (r["mood"] != "stai_state")
        print(f"{group}: {len(r)} tests, {(r['q'] < 0.05).sum()} with q < 0.05")
        parts.append(r)
    table = pd.concat(parts)
    (ROOT / "outputs").mkdir(exist_ok=True)
    table.to_csv(ROOT / "outputs" / "study1_all_tests.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
