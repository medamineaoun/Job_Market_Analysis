"""
Objective 1 — Salary Band Prediction
Predicts Low / Medium / High salary band from job features and skills.
"""

import json
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Salary Prediction", page_icon="📊", layout="wide")

# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    pipeline = joblib.load("artifacts/pipeline_salary.pkl")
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
COUNTRIES      = meta["countries"]
Q33            = meta["salary_q33"]
Q66            = meta["salary_q66"]

NUMERIC_FEAT = (
    ["skill_count", "experience_level", "job_month",
     "job_work_from_home", "job_no_degree_mention", "job_health_insurance"]
    + SKILL_COLS
)
CATEGORY_FEAT = ["job_category", "job_schedule_type", "job_country"]
BAND_LABELS   = ["Low", "Medium", "High"]
BAND_COLORS   = ["#EF553B", "#FFA15A", "#00CC96"]

# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("📊 Objective 1 — Salary Band Prediction")
st.markdown(
    "Fill in the job details below to predict whether it falls in a "
    "**Low**, **Medium**, or **High** salary band."
)
st.caption(
    f"Salary thresholds (from training data):  "
    f"Low < **${Q33:,.0f}** | Medium **${Q33:,.0f}–${Q66:,.0f}** | High > **${Q66:,.0f}**"
)

st.divider()

col_form, col_result = st.columns([1, 1], gap="large")

with col_form:
    st.subheader("Job Details")

    job_category = st.selectbox("Job Category", JOB_CATEGORIES, index=0)
    schedule     = st.selectbox("Schedule Type", SCHEDULE_TYPES, index=0)
    country      = st.selectbox("Country", COUNTRIES, index=0)

    exp_level  = st.select_slider(
        "Experience Level",
        options=[1, 2, 3],
        value=2,
        format_func=lambda x: {1: "1 – Junior/Entry", 2: "2 – Mid-Level", 3: "3 – Senior/Lead"}[x],
    )
    job_month = st.slider("Job Posted Month", 1, 12, 6,
                          help="Month when the job was posted (1=Jan, 12=Dec)")

    c1, c2, c3 = st.columns(3)
    remote     = c1.checkbox("Remote / WFH", value=False)
    no_degree  = c2.checkbox("No Degree Required", value=False)
    insurance  = c3.checkbox("Offers Health Insurance", value=False)

    st.markdown("**Required Skills**")
    selected_skills = st.multiselect(
        "Select skills mentioned in the job posting",
        options=TOP_SKILLS,
        default=[],
        help="Choose all skills that appear in the job listing",
    )

    predict_btn = st.button("Predict Salary Band", type="primary", use_container_width=True)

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
            "skill_count":          skill_count,
            "experience_level":     exp_level,
            "job_month":            job_month,
            "job_work_from_home":   int(remote),
            "job_no_degree_mention": int(no_degree),
            "job_health_insurance": int(insurance),
            "job_category":         job_category,
            "job_schedule_type":    schedule,
            "job_country":          country,
        }
        row.update(skill_vals)

        X_new = pd.DataFrame([row])[NUMERIC_FEAT + CATEGORY_FEAT]

        pred_class = pipeline.predict(X_new)[0]
        pred_proba = pipeline.predict_proba(X_new)[0]

        band_label = BAND_LABELS[pred_class]
        band_color = BAND_COLORS[pred_class]
        confidence = pred_proba[pred_class] * 100

        st.markdown(
            f"""
            <div style="background:{band_color}22; border-left:6px solid {band_color};
                        border-radius:8px; padding:20px; margin-bottom:16px;">
              <h2 style="color:{band_color}; margin:0;">
                {band_label} Salary Band
              </h2>
              <p style="margin:4px 0 0; color:#555;">
                Confidence: <strong>{confidence:.1f}%</strong>
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Probability bar chart
        fig = go.Figure(go.Bar(
            x=pred_proba * 100,
            y=BAND_LABELS,
            orientation="h",
            marker_color=BAND_COLORS,
            text=[f"{p*100:.1f}%" for p in pred_proba],
            textposition="outside",
        ))
        fig.update_layout(
            title="Probability per Band",
            xaxis_title="Probability (%)",
            xaxis=dict(range=[0, 110]),
            height=250,
            margin=dict(l=10, r=40, t=40, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Salary range hint
        ranges = {
            "Low":    f"Below ${Q33:,.0f} / year",
            "Medium": f"${Q33:,.0f} – ${Q66:,.0f} / year",
            "High":   f"Above ${Q66:,.0f} / year",
        }
        st.info(f"**Estimated salary range:** {ranges[band_label]}")

        # Input summary
        with st.expander("Input Summary"):
            summary = {
                "Job Category": job_category,
                "Schedule": schedule,
                "Country": country,
                "Experience Level": {1: "Junior", 2: "Mid-Level", 3: "Senior"}[exp_level],
                "Remote": remote,
                "No Degree Required": no_degree,
                "Health Insurance": insurance,
                "Skills": ", ".join(selected_skills) if selected_skills else "None selected",
            }
            for k, v in summary.items():
                st.markdown(f"- **{k}:** {v}")
    else:
        st.markdown(
            "<div style='text-align:center; color:#aaa; margin-top:60px;'>"
            "<p style='font-size:48px;'>📊</p>"
            "<p>Fill in the form and click <strong>Predict</strong></p>"
            "</div>",
            unsafe_allow_html=True,
        )

st.divider()

# ── Model info ─────────────────────────────────────────────────────────────────
with st.expander("Model Information"):
    c1, c2, c3 = st.columns(3)
    c1.metric("Algorithm", meta.get("obj1_model", "—").replace("Classifier", ""))
    c2.metric("Accuracy", f"{meta.get('obj1_accuracy', 0):.1%}")
    c3.metric("F1-Weighted", f"{meta.get('obj1_f1_weighted', 0):.3f}")
    st.markdown("""
**Features used:**
- Numeric: `skill_count`, `experience_level`, `job_month`, `job_work_from_home`,
  `job_no_degree_mention`, `job_health_insurance`, + 25 skill indicators
- Categorical: `job_category`, `job_schedule_type`, `job_country`

**Pipeline:** Median imputation → StandardScaler → OneHotEncoding → SelectKBest(k=35) → HistGradientBoosting
""")
