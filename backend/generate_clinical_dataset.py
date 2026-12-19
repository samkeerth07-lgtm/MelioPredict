"""
Generates a clinically grounded synthetic tabular dataset for Melioidosis risk screening.
NOTE: This is an epidemiology-informed synthetic dataset for experimental prototype
development and is NOT derived from real hospital patient records.
"""

import os
import numpy as np
import pandas as pd


def generate_dataset(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 81, size=n_samples)
    gender = rng.binomial(1, 0.54, size=n_samples)  # 1=male, 0=female

    # Comorbidities (prevalence increases realistically with age)
    age_factor = np.clip((age - 25) / 55.0, 0.0, 1.0)
    diabetes = rng.binomial(1, 0.12 + 0.24 * age_factor)
    kidney_disease = rng.binomial(1, 0.05 + 0.14 * age_factor)
    lung_disease = rng.binomial(1, 0.06 + 0.14 * age_factor)
    immune_disorder = rng.binomial(1, 0.06 + 0.08 * age_factor)

    # Environmental exposure (farming correlates with soil & rain exposure)
    farming_activity = rng.binomial(1, 0.34, size=n_samples)
    soil_contact = rng.binomial(1, np.where(farming_activity == 1, 0.72, 0.22))
    rain_exposure = rng.binomial(1, np.where(farming_activity == 1, 0.60, 0.28))
    flood_water = rng.binomial(1, np.where(rain_exposure == 1, 0.42, 0.15))
    open_wound = rng.binomial(1, np.where(farming_activity == 1, 0.35, 0.18))

    # Latent disease severity propensity (drives correlated symptoms + outcome)
    latent_risk = (
        -3.65
        + 1.25 * diabetes
        + 0.90 * kidney_disease
        + 0.75 * lung_disease
        + 1.00 * immune_disorder
        + 0.85 * soil_contact
        + 1.00 * flood_water
        + 0.55 * farming_activity
        + 0.85 * open_wound
        + 0.40 * rain_exposure
        + 0.70 * (open_wound * ((soil_contact == 1) | (flood_water == 1)).astype(int))
        + 0.50 * (age >= 45).astype(int)
        + 0.35 * (age >= 60).astype(int)
        + 0.20 * gender
        + rng.normal(0.0, 0.45, size=n_samples)
    )
    base_prob = 1.0 / (1.0 + np.exp(-latent_risk))

    # Symptoms correlate with underlying risk + independent background prevalence
    fever = rng.binomial(1, np.clip(0.14 + 0.62 * base_prob, 0.05, 0.95))
    weakness = rng.binomial(1, np.clip(0.18 + 0.50 * base_prob, 0.05, 0.95))
    skin_ulcer = rng.binomial(1, np.clip(0.08 + 0.56 * base_prob + 0.15 * open_wound, 0.05, 0.95))
    skin_redness = rng.binomial(1, np.clip(0.12 + 0.44 * base_prob + 0.20 * skin_ulcer, 0.05, 0.95))
    skin_swelling = rng.binomial(1, np.clip(0.10 + 0.42 * base_prob + 0.18 * skin_ulcer, 0.05, 0.95))
    persistent_cough = rng.binomial(1, np.clip(0.10 + 0.42 * base_prob + 0.22 * lung_disease, 0.05, 0.95))
    joint_pain = rng.binomial(1, np.clip(0.12 + 0.38 * base_prob, 0.05, 0.95))
    difficulty_moving = rng.binomial(1, np.clip(0.08 + 0.32 * base_prob + 0.22 * joint_pain, 0.05, 0.95))

    # Final clinical risk logit combining all 19 observed features
    final_logit = (
        latent_risk
        + 1.05 * fever
        + 0.45 * weakness
        + 0.55 * skin_redness
        + 0.60 * skin_swelling
        + 1.10 * skin_ulcer
        + 0.45 * joint_pain
        + 0.35 * difficulty_moving
        + 0.65 * persistent_cough
        - 2.20
    )
    risk_prob = 1.0 / (1.0 + np.exp(-final_logit))
    risk = rng.binomial(1, risk_prob)

    df = pd.DataFrame({
        "fever": fever,
        "weakness": weakness,
        "skin_redness": skin_redness,
        "skin_swelling": skin_swelling,
        "skin_ulcer": skin_ulcer,
        "joint_pain": joint_pain,
        "difficulty_moving": difficulty_moving,
        "persistent_cough": persistent_cough,
        "diabetes": diabetes,
        "kidney_disease": kidney_disease,
        "lung_disease": lung_disease,
        "immune_disorder": immune_disorder,
        "soil_contact": soil_contact,
        "flood_water": flood_water,
        "farming_activity": farming_activity,
        "open_wound": open_wound,
        "rain_exposure": rain_exposure,
        "age": age,
        "gender": gender,
        "risk": risk,
    })
    return df


if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.csv")
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(f"[OK] Generated {len(df)} clinical-guideline-weighted synthetic rows -> {out_path}")
    print("Risk balance:\n", df["risk"].value_counts(normalize=True).round(3))
