# Maternal Health Risk Prioritization Decision Support Dashboard

**RHU Rosario, Agusan del Sur** | Capstone Project 1, Proposal 1 | BSIS 3A, Agusan del Sur State University

Interactive Streamlit dashboard that uses **K-Means clustering** and **classification**
(Decision Tree, Random Forest, Logistic Regression) to profile maternal health risk and
rank pregnant women for prenatal follow-up.

> **The bundled data is SYNTHETIC.** No row is a real woman, and nothing the dashboard shows
> is a finding about Rosario. It exists so the system can be built, demonstrated and tested
> before the RHU releases real de-identified records. Outputs are screening aids, not
> diagnoses; clinical judgment stays with licensed health professionals.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit dashboard, with the six required modules as tabs |
| `rules.py` | Editable decision rules: priority score, priority levels, suggested actions, cluster profile cards, small-group suppression |
| `generate_data.py` | Rebuilds the synthetic CSV (`python generate_data.py --n 960 --seed 42`) |
| `rosario_maternal_health_clean.csv` | Clean synthetic dataset: 960 records, 2020-2025, no missing values |
| `requirements.txt` | Python packages |
| `README.md` | This file |

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## The six required modules

1. **Data Exploration** - overview, summary statistics, missing-value chart, distributions, registrations per year by barangay
2. **Data Mining Analysis** - K-Means elbow / silhouette / Davies-Bouldin; model comparison (recall, precision, F1, PR-AUC, ROC-AUC); confusion matrix; threshold slider
3. **Interactive Visualization** - sidebar filters (year, barangay, age group, travel time, cluster); cluster comparison; drill-down barangay -> purok -> priority list
4. **Interpretation and Insights** - plain-language cluster cards, decision-tree rules, permutation importance, screening-aid note
5. **Decision Support** - prioritized action table with editable score weights and a suggested action per woman
6. **Reporting** - downloads: BHW follow-up list, barangay summary, cluster report, summary note (small groups suppressed)

## How the methods follow the proposal

- **Target:** `high_risk_outcome` = documented maternal/neonatal complication, preterm birth, low birth weight, or referral (defined with the RHU).
- **No label leakage:** predictors are limited to what is known at or shortly after the first prenatal visit (age, parity, gestational week at first visit, BMI, blood pressure, anemia, previous complication, travel time). Visits completed is **off by default**; a sidebar checkbox adds it for retrospective analysis. Barangay is not a predictor.
- **Validation:** stratified 5-fold cross-validation on earlier years, plus a temporal hold-out on the latest year. Priority-list risk scores are out-of-fold predictions, so no woman is scored by a model that saw her own outcome.
- **Imbalance:** class weighting inside the models. SMOTE (proposal Section 6, "if needed") is not included; add it with `imblearn.pipeline.Pipeline` inside the training folds if recall is too low on real data.
- **Priority score:** `weights x (predicted risk, cluster profile, overdue visits)`, normalised to 0-1. Defaults 0.5 / 0.3 / 0.2, adjustable in the sidebar and meant to be agreed with the RHU.

## Switching to real data

1. Complete the steps in the proposal's data acquisition plan: adviser endorsement, request letter, Data Sharing Agreement (Data Privacy Act of 2012, RA 10173), RHU-side de-identification, ethics review.
2. Produce a CSV with the same columns as `rosario_maternal_health_clean.csv`. Required: `record_id, reg_year, barangay, purok, age, parity, gest_wk_first_visit, visits_done, bmi_cat, bp_cat, anemia_flag, prev_complication, travel_cat, high_risk_outcome` (Yes/No columns: `anemia_flag, prev_complication, high_risk_outcome`). Other columns may be present.
3. Use the sidebar uploader, or replace the bundled CSV. Run it **locally or on an approved RHU/university server**.

**Never commit real data to GitHub, and never deploy real data to Streamlit Community Cloud.** Community Cloud is for the synthetic demo only.

## Known limits

- Barangay names are placeholders (`Brgy A` ... `Brgy J`); the synthetic risk patterns were built into the generator, so the models rediscovering them says nothing about Rosario.
- Hold-out metrics come from one year (about 190 records, about 35 high-risk cases) and will be noisy; report them with that caveat.
