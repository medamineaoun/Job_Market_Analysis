"""
Objective 5 — Recruitment Potential Prediction
Predicts whether a company offering a job also provides health insurance
(binary classification — a proxy for recruitment quality).
"""

import json
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Recruitment Potential", page_icon="🎯", layout="wide")

# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    pipeline = joblib.load("artifacts/pipeline_rec.pkl")
    with open("artifacts/metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return pipeline, meta

try:
    pipeline, meta = load_artifacts()
except FileNotFoundError:
    st.error("Artifacts not found. Run `python train.py` first.")
    st.stop()

TOP_SKILLS     = meta["top_skills"]
SKILL_COLS     = meta["skill_cols"]
JOB_CATEGORIES = meta["job_categories"]
SCHEDULE_TYPES = meta["schedule_types"]

FEAT_REC_NUM = (
    ["skill_count", "experience_level", "job_work_from_home", "job_no_degree_mention"]
    + SKILL_COLS
)
FEAT_REC_CAT = ["job_category", "job_schedule_type"]

# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("🎯 Objective 5 — Recruitment Potential Prediction")
st.markdown(
    "Predict whether a job posting comes from a company that **offers health insurance** — "
    "a strong signal of recruitment quality, company maturity, and total compensation value."
)
st.info(
    "**Why health insurance?** In the dataset, offering health insurance correlates with "
    "larger, more established companies that invest more in benefits packages. "
    "This is a meaningful binary recruitment quality indicator.",
    icon="ℹ️",
)

st.divider()

col_form, col_result = st.columns([1, 1], gap="large")

with col_form:
    st.subheader("Job Posting Details")

    job_category = st.selectbox("Job Category", JOB_CATEGORIES, index=0)
    schedule     = st.selectbox("Schedule Type", SCHEDULE_TYPES, index=0)

    exp_level = st.select_slider(
        "Experience Level",
        options=[1, 2, 3],
        value=2,
        format_func=lambda x: {1: "1 – Junior/Entry", 2: "2 – Mid-Level", 3: "3 – Senior/Lead"}[x],
    )

    c1, c2 = st.columns(2)
    remote   = c1.checkbox("Remote / WFH", value=False)
    no_deg   = c2.checkbox("No Degree Mention", value=False)

    st.markdown("**Required Skills**")
    selected_skills = st.multiselect(
        "Select skills in the job posting",
        options=TOP_SKILLS,
        default=[],
    )

    predict_btn = st.button(
        "Predict Recruitment Potential", type="primary", use_container_width=True
    )

# ── Prediction ─────────────────────────────────────────────────────────────────
with col_result:
    st.subheader("Prediction Result")

    if predict_btn:
        skill_count = len(selected_skills)
        skill_vals  = {col: 0 for col in SKILL_COLS}
        for skill in selected_skills:
            col_name = f'skill_{skill.replace(" ", "_").replace("-", "_").replace("/", "_")}'
            if col_name in skill_vals:
                skill_vals[col_name] = 1

        row = {
            "skill_count":           skill_count,
            "experience_level":      exp_level,
            "job_work_from_home":    int(remote),
            "job_no_degree_mention": int(no_deg),
            "job_category":          job_category,
            "job_schedule_type":     schedule,
        }
        row.update(skill_vals)

        X_new = pd.DataFrame([row])[FEAT_REC_NUM + FEAT_REC_CAT]

        pred_class = pipeline.predict(X_new)[0]
        pred_proba = pipeline.predict_proba(X_new)[0]

        prob_yes = pred_proba[1]
        prob_no  = pred_proba[0]
        label    = "Offers Health Insurance" if pred_class == 1 else "No Health Insurance"
        color    = "#00CC96" if pred_class == 1 else "#EF553B"
        icon     = "✅" if pred_class == 1 else "❌"

        st.markdown(
            f"""
            <div style="background:{color}22; border-left:6px solid {color};
                        border-radius:8px; padding:20px; margin-bottom:16px;">
              <h2 style="color:{color}; margin:0;">{icon} {label}</h2>
              <p style="margin:6px 0 0; color:#555;">
                Probability of offering insurance: <strong>{prob_yes:.1%}</strong>
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob_yes * 100,
            number={"suffix": "%", "font": {"size": 36}},
            title={"text": "Health Insurance Probability", "font": {"size": 14}},
            delta={"reference": 50, "relative": False,
                   "valueformat": ".1f",
                   "prefix": "vs 50%: "},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "bgcolor": "white",
                "borderwidth": 2,
                "bordercolor": "#ddd",
                "steps": [
                    {"range": [0, 33],  "color": "#FFDDD6"},
                    {"range": [33, 66], "color": "#FFF3CC"},
                    {"range": [66, 100],"color": "#DFFFF0"},
                ],
                "threshold": {
                    "line": {"color": "#333", "width": 3},
                    "thickness": 0.8,
                    "value": 50,
                },
            },
        ))
        fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Binary probability bars
        fig_bar = go.Figure(go.Bar(
            x=[prob_no * 100, prob_yes * 100],
            y=["No Insurance", "Offers Insurance"],
            orientation="h",
            marker_color=["#EF553B", "#00CC96"],
            text=[f"{prob_no*100:.1f}%", f"{prob_yes*100:.1f}%"],
            textposition="outside",
        ))
        fig_bar.update_layout(
            xaxis=dict(range=[0, 115]),
            height=160,
            margin=dict(l=10, r=60, t=10, b=10),
            title="Class Probabilities",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # Interpretation
        if prob_yes >= 0.70:
            st.success(
                "**High recruitment potential.** This job profile strongly suggests "
                "an established company with good benefits."
            )
        elif prob_yes >= 0.45:
            st.warning(
                "**Moderate recruitment potential.** Health insurance is possible "
                "but not strongly indicated by this profile."
            )
        else:
            st.error(
                "**Lower recruitment potential.** This profile is typical of postings "
                "from smaller companies or contractors without health benefits."
            )

        # Input summary
        with st.expander("Input Summary"):
            summary = {
                "Job Category": job_category,
                "Schedule": schedule,
                "Experience": {1: "Junior", 2: "Mid-Level", 3: "Senior"}[exp_level],
                "Remote": remote,
                "No Degree Required": no_deg,
                "Skills": ", ".join(selected_skills) if selected_skills else "None",
            }
            for k, v in summary.items():
                st.markdown(f"- **{k}:** {v}")
    else:
        st.markdown(
            "<div style='text-align:center; color:#aaa; margin-top:60px;'>"
            "<p style='font-size:48px;'>🎯</p>"
            "<p>Fill in the form and click <strong>Predict</strong></p>"
            "</div>",
            unsafe_allow_html=True,
        )

st.divider()

with st.expander("Model Information"):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Algorithm", meta.get("obj5_model", "—").split("+")[0].strip())
    c2.metric("Accuracy", f"{meta.get('obj5_accuracy', 0):.1%}")
    c3.metric("ROC-AUC", f"{meta.get('obj5_roc_auc', 0):.3f}")
    c4.metric("F1 Score", f"{meta.get('obj5_f1', 0):.3f}")
    st.markdown("""
**Features used:**
- Numeric: `skill_count`, `experience_level`, `job_work_from_home`,
  `job_no_degree_mention`, + 25 skill indicators
- Categorical: `job_category`, `job_schedule_type`

**Pipeline:** Median imputation → StandardScaler → OneHotEncoding → SMOTE (if imbalanced) → HistGradientBoosting

**Target:** `job_health_insurance` (binary: 0=No insurance, 1=Offers insurance)

**Note:** `job_health_insurance` is NOT used as a feature — it is the target variable only.
""")

    c_prec, c_rec = st.columns(2)
    c_prec.metric("Precision", f"{meta.get('obj5_precision', 0):.3f}")
    c_rec.metric("Recall", f"{meta.get('obj5_recall', 0):.3f}")
