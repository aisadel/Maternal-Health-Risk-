"""
rules.py
Decision-support rules for the Rosario maternal health dashboard.

Everything here is a transparent, editable business rule - no model code.
The dashboard uses these rules to turn model output (risk probability,
cluster profile, overdue visits) into a ranked priority list and a suggested
action. The outputs are SCREENING AIDS. Clinical judgment stays with
licensed health professionals (see proposal, Sections 2 and 6).
"""
import numpy as np
import pandas as pd

# Weights shown in the dashboard wireframe; agreed with the RHU in practice.
DEFAULT_WEIGHTS = {"risk": 0.5, "cluster": 0.3, "overdue": 0.2}

# Priority level cut-offs on the 0-1 priority score (editable in the sidebar).
DEFAULT_HIGH_CUTOFF = 0.62
DEFAULT_MEDIUM_CUTOFF = 0.42

# A woman is "overdue" when she has completed fewer prenatal visits than this.
# The DOH minimum is 4; WHO (2016) recommends 8 contacts.
DEFAULT_MIN_VISITS = 4

# Smallest group size shown in summaries and downloads (small-cell suppression).
DEFAULT_MIN_GROUP = 5

SCREENING_NOTE = (
    "Screening aid only. Scores and profiles do not diagnose. "
    "Clinical judgment remains with licensed health professionals."
)


# ---------------------------------------------------------------- scoring ---
def cluster_component(clusters: pd.Series, outcome: pd.Series) -> pd.Series:
    """Cluster risk component: the cluster's observed high-risk rate,
    scaled so the highest-rate cluster = 1.0."""
    rate = outcome.groupby(clusters).mean()
    top = rate.max()
    scaled = rate / top if top > 0 else rate * 0.0
    return clusters.map(scaled).astype(float)


def priority_score(risk_prob, cluster_comp, overdue, weights: dict) -> pd.Series:
    """Weighted average of predicted risk, cluster component and overdue flag.
    Weights are normalised so the score always lies between 0 and 1."""
    w_total = sum(weights.values())
    if w_total <= 0:
        raise ValueError("At least one weight must be above zero.")
    score = (
        weights["risk"] * np.asarray(risk_prob, dtype=float)
        + weights["cluster"] * np.asarray(cluster_comp, dtype=float)
        + weights["overdue"] * np.asarray(overdue, dtype=float)
    ) / w_total
    return pd.Series(score, index=getattr(risk_prob, "index", None))


def priority_level(score: pd.Series, high: float, medium: float) -> pd.Series:
    if medium > high:
        raise ValueError("Medium cut-off cannot exceed the High cut-off.")
    return pd.Series(
        np.select([score >= high, score >= medium], ["High", "Medium"], default="Routine"),
        index=score.index,
    )


# ---------------------------------------------------------------- actions ---
def suggest_action(row: pd.Series, min_visits: int = DEFAULT_MIN_VISITS) -> str:
    """Rule-based suggested management action for one woman (max three)."""
    actions = []
    if row["visits_done"] < min_visits and row["gest_wk_first_visit"] >= 14:
        actions.append("Earlier case-finding via BHW; schedule home visit")
    if row["travel_cat"] == "Far" and row["visits_done"] < min_visits:
        actions.append("Outreach clinic or scheduled home visit")
    if row["bmi_cat"] == "Underweight" or row["anemia_flag"] == 1:
        actions.append("Nutrition referral and supplementation linkage")
    if row["bp_cat"] == "High" or row["prev_complication"] == 1:
        actions.append("Refer to RHU physician; plan facility delivery")
    if row["age"] < 20:
        actions.append("Adolescent pregnancy counselling and closer follow-up")
    if not actions and row["visits_done"] < min_visits:
        actions.append("Send BHW reminder for next prenatal visit")
    if not actions:
        actions.append("Routine prenatal schedule")
    return "; ".join(actions[:3])


# ----------------------------------------------------------- cluster cards ---
CLUSTER_TRAITS = [
    # (key, test(summary, overall) -> bool, short label, suggested response)
    ("late", lambda s, o: s["gest_wk_first_visit"] - o["gest_wk_first_visit"] >= 2.0,
     "late first visit", "earlier case-finding through BHWs"),
    ("few", lambda s, o: o["visits_done"] - s["visits_done"] >= 1.0,
     "few visits completed", "BHW reminders and scheduled home visits"),
    ("far", lambda s, o: s["pct_far"] - o["pct_far"] >= 0.15,
     "far from the RHU", "outreach clinics near the barangay"),
    ("nutrition", lambda s, o: (s["pct_underweight"] - o["pct_underweight"] >= 0.10)
     or (s["pct_anemia"] - o["pct_anemia"] >= 0.08),
     "low BMI / anemia", "nutrition and supplementation linkage"),
    ("teen", lambda s, o: s["pct_teen"] - o["pct_teen"] >= 0.10,
     "younger mothers", "adolescent-friendly counselling and follow-up"),
    ("parity", lambda s, o: s["parity"] - o["parity"] >= 1.0,
     "higher parity", "family planning counselling and delivery planning"),
]


def _upfirst(text: str) -> str:
    """Capitalise only the first letter (keeps RHU, BHW, BMI intact)."""
    return text[:1].upper() + text[1:]


def describe_cluster(summary: pd.Series, overall: pd.Series) -> dict:
    """Turn one cluster's averages into a label, plain-language description
    and suggested management response. `summary` and `overall` need:
    n, share, high_risk_rate, age, parity, gest_wk_first_visit, visits_done,
    pct_far, pct_underweight, pct_anemia, pct_teen."""
    hits = [(lab, act) for _, test, lab, act in CLUSTER_TRAITS if test(summary, overall)]
    if hits:
        label = _upfirst(" + ".join(lab for lab, _ in hits[:2]))
        action = "; ".join(act for _, act in hits[:3])
    elif summary["high_risk_rate"] <= overall["high_risk_rate"]:
        label, action = "Lower-risk profile", "routine prenatal schedule"
    else:
        label, action = "Mixed profile", "review individual records with RHU staff"

    desc = (
        f"{int(summary['n'])} women ({summary['share']:.0%} of records). "
        f"High-risk outcome rate {summary['high_risk_rate']:.0%} "
        f"vs {overall['high_risk_rate']:.0%} overall. "
        f"Average age {summary['age']:.0f}, first visit at week "
        f"{summary['gest_wk_first_visit']:.0f}, {summary['visits_done']:.1f} visits."
    )
    return {"label": label, "description": desc, "action": _upfirst(action)}


# ------------------------------------------------------------ suppression ---
def suppress_small(df: pd.DataFrame, count_col: str, min_n: int, value_cols: list) -> pd.DataFrame:
    """Blank out rates/values for groups smaller than min_n (small-group
    suppression for downloads and summary tables)."""
    out = df.copy()
    small = out[count_col] < min_n
    for c in value_cols:
        out[c] = out[c].astype("object")
        out.loc[small, c] = f"suppressed (n<{min_n})"
    return out
