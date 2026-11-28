"""
generate_data.py
Creates a SYNTHETIC, de-identified maternal health dataset for the
Rosario RHU decision-support dashboard (Capstone Project 1, Proposal 1).

IMPORTANT
- Every row is artificial. Nothing here is real patient data and no finding
  from this file may be reported as a result about Rosario.
- Barangay names are placeholders ("Brgy A" ... "Brgy J"). Replace them with
  the real barangay names when real, de-identified RHU data is released.
- The schema matches Section 5 of the proposal, so a real extract with the
  same columns can be dropped into the dashboard unchanged.

Usage:
    python generate_data.py                 # 960 records, seed 42
    python generate_data.py --n 1200 --seed 7
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT_FILE = Path(__file__).parent / "rosario_maternal_health_clean.csv"
BARANGAYS = [f"Brgy {c}" for c in "ABCDEFGHIJ"]
YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
TARGET_HIGH_RISK_RATE = 0.22
# Multiplies the built-in risk effects so the demo models have something to learn.
SIGNAL_STRENGTH = 1.6


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate(n: int = 960, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Barangay remoteness (0 = beside the RHU, 1 = very far) and size weights
    remote = dict(zip(BARANGAYS, np.linspace(0.05, 0.95, len(BARANGAYS))))
    size_w = rng.dirichlet(np.full(len(BARANGAYS), 6.0))

    barangay = rng.choice(BARANGAYS, size=n, p=size_w)
    rem = np.array([remote[b] for b in barangay])
    purok = np.array([f"Purok {rng.integers(1, 5)}" for _ in range(n)])
    year = rng.choice(YEARS, size=n, p=[0.15, 0.15, 0.16, 0.17, 0.18, 0.19])

    # Maternal characteristics
    age = np.clip(np.round(rng.normal(26.5, 6.5, n)), 15, 44).astype(int)
    lam = np.clip((age - 18) / 6.0, 0, None) * 0.95
    parity = np.minimum(rng.poisson(lam), 8)
    gravidity = parity + 1 + (rng.random(n) < 0.12).astype(int)

    gest_first = np.clip(
        np.round(rng.normal(10.5 + 5.0 * rem + 2.0 * (age < 20), 3.5)), 4, 34
    ).astype(int)
    visits = np.clip(
        np.round(rng.normal(7.3 - 0.22 * (gest_first - 10) - 1.8 * rem, 1.7)), 0, 12
    ).astype(int)

    bmi_levels = ["Underweight", "Normal", "Overweight", "Obese"]
    bmi_cat = []
    for r in rem:
        probs = np.array([0.14 + 0.06 * r, 0.56 - 0.04 * r, 0.21 - 0.02 * r, 0.09])
        bmi_cat.append(rng.choice(bmi_levels, p=probs / probs.sum()))
    bmi_cat = np.array(bmi_cat)
    p_high_bp = 0.04 + 0.004 * np.clip(age - 25, 0, None) + 0.05 * np.isin(bmi_cat, ["Overweight", "Obese"])
    u = rng.random(n)
    bp_cat = np.where(u < p_high_bp, "High", np.where(u < p_high_bp + 0.12, "Elevated", "Normal"))

    anemia = (rng.random(n) < 0.15 + 0.10 * (bmi_cat == "Underweight") + 0.10 * rem).astype(int)
    prev_comp = (rng.random(n) < 0.04 + 0.05 * (parity >= 4)).astype(int)
    tt_status = np.where(rng.random(n) < 0.86 - 0.12 * rem, "Complete", "Incomplete")
    travel = np.where(rem < 0.33, "Near", np.where(rem < 0.66, "Moderate", "Far"))
    # a few women live closer/farther than their barangay average
    flip = rng.random(n) < 0.10
    travel = np.where(flip & (travel == "Near"), "Moderate", travel)
    travel = np.where(flip & (travel == "Far"), "Moderate", travel)

    # Latent risk -> outcome (known only after delivery, never a predictor)
    def logit(intercept):
        effects = (
            0.8 * (age < 20) + 0.5 * (age >= 35)
            + 0.25 * np.clip(parity - 3, 0, None)
            + 0.07 * np.clip(gest_first - 12, 0, None)
            + 0.6 * (bmi_cat == "Underweight") + 0.3 * (bmi_cat == "Obese")
            + 0.7 * (bp_cat == "High") + 0.25 * (bp_cat == "Elevated")
            + 0.7 * anemia + 0.9 * prev_comp
            + 0.5 * (travel == "Far") + 0.2 * (travel == "Moderate")
            - 0.12 * (visits - 6)
        )
        return intercept + SIGNAL_STRENGTH * effects

    noise = rng.normal(0, 0.4, n)
    lo, hi = -8.0, 2.0
    for _ in range(40):  # bisection so the overall rate hits the target
        mid = (lo + hi) / 2
        if _sigmoid(logit(mid) + noise).mean() > TARGET_HIGH_RISK_RATE:
            hi = mid
        else:
            lo = mid
    p_risk = _sigmoid(logit((lo + hi) / 2) + noise)
    high_risk = (rng.random(n) < p_risk).astype(int)

    # Delivery and newborn fields (outcome-side information)
    cs_p = np.where(high_risk == 1, 0.30, 0.12)
    delivery_type = np.where(rng.random(n) < cs_p, "Cesarean", "Normal vaginal")
    home_p = np.clip(0.04 + 0.14 * rem - 0.05 * high_risk, 0.01, None)
    delivery_place = np.where(rng.random(n) < home_p, "Home", "Health facility")
    attendant = np.where(
        delivery_place == "Home",
        rng.choice(["Hilot/TBA", "Family member"], size=n, p=[0.8, 0.2]),
        rng.choice(["Midwife", "Nurse", "Physician"], size=n, p=[0.55, 0.2, 0.25]),
    )
    low_bw = (rng.random(n) < np.where(high_risk == 1, 0.35, 0.03))
    birth_weight = np.where(low_bw, "Low (<2500 g)", "Normal")

    df = pd.DataFrame(
        {
            "year_registered": year,
            "barangay": barangay,
            "purok": purok,
            "age": age,
            "parity": parity,
            "gravidity": gravidity,
            "gest_wk_first_visit": gest_first,
            "visits_done": visits,
            "bmi_cat": bmi_cat,
            "bp_cat": bp_cat,
            "anemia_flag": np.where(anemia == 1, "Yes", "No"),
            "tt_status": tt_status,
            "prev_complication": np.where(prev_comp == 1, "Yes", "No"),
            "travel_cat": travel,
            "delivery_type": delivery_type,
            "delivery_place": delivery_place,
            "birth_attendant": attendant,
            "birth_weight_cat": birth_weight,
            "high_risk_outcome": np.where(high_risk == 1, "Yes", "No"),
        }
    )
    df = df.sort_values(["year_registered", "barangay"], kind="stable").reset_index(drop=True)
    df.insert(0, "record_id", [f"R-{i:04d}" for i in range(1, len(df) + 1)])
    df = df.rename(columns={"year_registered": "reg_year"})
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=960, help="number of records")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=OUT_FILE)
    args = ap.parse_args()

    df = generate(args.n, args.seed)
    assert df.isna().sum().sum() == 0, "clean file must have no missing values"
    assert df["record_id"].is_unique
    df.to_csv(args.out, index=False)
    rate = (df["high_risk_outcome"] == "Yes").mean()
    print(f"Wrote {len(df)} synthetic records to {args.out}")
    print(f"High-risk outcome rate: {rate:.1%}")


if __name__ == "__main__":
    main()
