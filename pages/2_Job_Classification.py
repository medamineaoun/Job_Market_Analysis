"""
Objective 2 — Job Offer Classification
Classifies a job posting into one of the 8 job categories.
"""

import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Job Classification", page_icon="🏷️", layout="wide")

# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    pipeline  = joblib.load("artifacts/pipeline_clf.pkl")
    le_target = joblib.load("artifacts/label_encoder.pkl")
    with open("artifacts/metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return pipeline, le_target, meta

try:
    pipeline, le_target, meta = load_artifacts()
except FileNotFoundError:
    st.error("Artifacts not found. Run `python train.py` first.")
    st.stop()

TOP_SKILLS     = meta["top_skills"]
SKILL_COLS     = meta["skill_cols"]
SCHEDULE_TYPES = meta["schedule_types"]
CLF_CLASSES    = meta["clf_classes"]

FEAT_CLF_NUM = (
    ["skill_count", "experience_level",
     "job_work_from_home", "job_no_degree_mention", "job_health_insurance"]
    + SKILL_COLS
)
FEAT_CLF_CAT = ["job_schedule_type"]

# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("🏷️ Objective 2 — Job Category Classification")
st.markdown(
    "Describe a job posting's attributes and required skills. "
    "The model will classify it into one of **"
    + str(len(CLF_CLASSES))
    + " job categories**."
)

st.divider()

col_form, col_result = st.columns([1, 1], gap="large")

with col_form:
    st.subheader("Job Attributes")

    schedule = st.selectbox("Schedule Type", SCHEDULE_TYPES, index=0)

    exp_level = st.select_slider(
        "Experience Level",
        options=[1, 2, 3],
        value=2,
        format_func=lambda x: {1: "1 – Junior/Entry", 2: "2 – Mid-Level", 3: "3 – Senior/Lead"}[x],
    )

    c1, c2, c3 = st.columns(3)
    remote    = c1.checkbox("Remote / WFH", value=False)
    no_degree = c2.checkbox("No Degree Required", value=False)
    insurance = c3.checkbox("Offers Health Insurance", value=False)

    st.markdown("**Required Skills** *(select all that apply)*")
    selected_skills = st.multiselect(
        "Skills listed in the job posting",
        options=TOP_SKILLS,
        default=[],
    )

    predict_btn = st.button("Classify Job", type="primary", use_container_width=True)

# ── Prediction ─────────────────────────────────────────────────────────────────
with col_result:
    st.subheader("Classification Result")

    if predict_btn:
        if not selected_skills:
            st.warning(
                "No skills selected — the model will classify based on job attributes only. "
                "For better accuracy, add at least 2–3 skills."
            )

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
            "job_no_degree_mention": int(no_degree),
            "job_health_insurance":  int(insurance),
            "job_schedule_type":     schedule,
        }
        row.update(skill_vals)

        X_new = pd.DataFrame([row])[FEAT_CLF_NUM + FEAT_CLF_CAT]

        pred_idx   = pipeline.predict(X_new)[0]
        pred_proba = pipeline.predict_proba(X_new)[0]

        pred_label  = CLF_CLASSES[pred_idx]
        confidence  = pred_proba[pred_idx] * 100

        st.markdown(
            f"""
            <div style="background:#636EFA22; border-left:6px solid #636EFA;
                        border-radius:8px; padding:20px; margin-bottom:16px;">
              <h2 style="color:#636EFA; margin:0;">{pred_label}</h2>
              <p style="margin:4px 0 0; color:#555;">
                Confidence: <strong>{confidence:.1f}%</strong>
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Probability bar chart — show all classes sorted
        sorted_idx = np.argsort(pred_proba)[::-1]
        fig = go.Figure(go.Bar(
            x=pred_proba[sorted_idx] * 100,
            y=[CLF_CLASSES[i] for i in sorted_idx],
            orientation="h",
            marker_color=[
                "#636EFA" if i == pred_idx else "#AAAAAA"
                for i in sorted_idx
            ],
            text=[f"{pred_proba[i]*100:.1f}%" for i in sorted_idx],
            textposition="outside",
        ))
        fig.update_layout(
            title="Probability per Job Category",
            xaxis_title="Probability (%)",
            xaxis=dict(range=[0, 115]),
            height=max(300, len(CLF_CLASSES) * 38),
            margin=dict(l=10, r=60, t=40, b=10),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Top-3 predictions
        top3_idx = np.argsort(pred_proba)[::-1][:3]
        st.markdown("**Top 3 Predictions:**")
        for rank, i in enumerate(top3_idx, 1):
            medal = ["🥇", "🥈", "🥉"][rank - 1]
            st.markdown(
                f"{medal} **{CLF_CLASSES[i]}** — {pred_proba[i]*100:.1f}%"
            )
    else:
        st.markdown(
            "<div style='text-align:center; color:#aaa; margin-top:60px;'>"
            "<p style='font-size:48px;'>🏷️</p>"
            "<p>Fill in the form and click <strong>Classify Job</strong></p>"
            "</div>",
            unsafe_allow_html=True,
        )

st.divider()

# ── Classes overview ──────────────────────────────────────────────────────────
with st.expander("Job Categories in This Model"):
    cols = st.columns(4)
    for i, cat in enumerate(sorted(CLF_CLASSES)):
        cols[i % 4].markdown(f"- {cat}")

with st.expander("Model Information"):
    c1, c2, c3 = st.columns(3)
    c1.metric("Algorithm", meta.get("obj2_model", "—").replace("Classifier", ""))
    c2.metric("Accuracy", f"{meta.get('obj2_accuracy', 0):.1%}")
    c3.metric("F1-Weighted", f"{meta.get('obj2_f1_weighted', 0):.3f}")
    st.markdown("""
**Features used:**
- Numeric: `skill_count`, `experience_level`, `job_work_from_home`,
  `job_no_degree_mention`, `job_health_insurance`, + 25 skill indicators
- Categorical: `job_schedule_type`

**Pipeline:** Median imputation → StandardScaler → OneHotEncoding → SelectKBest(k=25) → HistGradientBoosting

**Target:** `job_category` — merged job titles (Senior/Junior variants → base type)
""")
