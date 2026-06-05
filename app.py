"""
app.py — Streamlit home page for the Job Market ML Analysis project.
Run with: streamlit run app.py
"""

import json
import os
import streamlit as st

st.set_page_config(
    page_title="Job Market ML Analysis",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARTIFACTS_READY = os.path.exists("artifacts/metadata.json")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("💼 Job Market ML")
    st.caption("University ML Project")
    st.divider()
    st.markdown("""
**Navigate to an objective:**

1. 📊 Salary Prediction
2. 🏷️ Job Classification
3. 🔍 CV Matching
4. 🗂️ Job Clustering
5. 🎯 Recruitment Potential
6. 🧠 CV Deep Learning
""")
    if ARTIFACTS_READY:
        with open("artifacts/metadata.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        st.divider()
        st.success("Models trained ✓")
        st.caption(f"Obj 1 Accuracy: **{meta.get('obj1_accuracy', '—')}**")
        st.caption(f"Obj 2 Accuracy: **{meta.get('obj2_accuracy', '—')}**")
        st.caption(f"Obj 4 k={meta.get('optimal_k', '—')} Sil={meta.get('km_silhouette', '—')}")
        st.caption(f"Obj 5 ROC-AUC: **{meta.get('obj5_roc_auc', '—')}**")
    else:
        st.warning("Run `python train.py` first")

# ── Main page ──────────────────────────────────────────────────────────────────
st.title("💼 Job Market Analysis — ML Project")
st.markdown(
    "A multi-objective machine learning application applied to real job posting data."
)

if not ARTIFACTS_READY:
    st.error(
        "**Models not found.** Please run `python train.py` in your terminal first "
        "to train the models and generate the artifacts folder."
    )
    st.code("python train.py", language="bash")
    st.stop()

with open("artifacts/metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

# ── KPI cards ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Obj 1 Accuracy", f"{meta.get('obj1_accuracy', 0):.1%}")
c2.metric("Obj 2 Accuracy", f"{meta.get('obj2_accuracy', 0):.1%}")
c3.metric("Obj 3", "Jaccard")
c4.metric("Obj 4 Clusters", meta.get("optimal_k", "—"))
c5.metric("Obj 5 ROC-AUC", f"{meta.get('obj5_roc_auc', 0):.3f}")

st.divider()

# ── Objectives cards ──────────────────────────────────────────────────────────
st.subheader("Project Objectives")

cols = st.columns(3)
with cols[0]:
    st.info("### 📊 Obj 1 — Salary Band Prediction\n"
            "Predicts whether a job falls in a **Low**, **Medium**, or **High** salary "
            "band using job features and required skills.\n\n"
            f"**Model:** {meta.get('obj1_model', 'HistGradientBoosting')}  \n"
            f"**Accuracy:** {meta.get('obj1_accuracy', '—')}  \n"
            f"**F1-weighted:** {meta.get('obj1_f1_weighted', '—')}")

with cols[1]:
    st.info("### 🏷️ Obj 2 — Job Classification\n"
            "Classifies a job posting into one of **8 job categories** "
            "(Data Analyst, Data Engineer, Data Scientist…) based on skills and attributes.\n\n"
            f"**Model:** {meta.get('obj2_model', 'HistGradientBoosting')}  \n"
            f"**Accuracy:** {meta.get('obj2_accuracy', '—')}  \n"
            f"**F1-weighted:** {meta.get('obj2_f1_weighted', '—')}")

with cols[2]:
    st.info("### 🔍 Obj 3 — CV–Job Matching\n"
            "Matches your CV skills against all job postings using "
            "**weighted Jaccard similarity**, returning the top-N most relevant jobs.\n\n"
            "**Method:** Vectorized Jaccard + Coverage  \n"
            "**No training required** — runs on the full dataset")

cols2 = st.columns(2)
with cols2[0]:
    st.info("### 🗂️ Obj 4 — Job Market Clustering\n"
            "Groups jobs into clusters using **K-Means** with optimal k selected "
            "by silhouette score, visualised with PCA.\n\n"
            f"**Model:** KMeans (k={meta.get('optimal_k', '—')})  \n"
            f"**Silhouette Score:** {meta.get('km_silhouette', '—')}")

with cols2[1]:
    st.info("### 🎯 Obj 5 — Recruitment Potential\n"
            "Predicts whether a company offering a job also provides **health insurance** "
            "— a proxy for recruitment quality and company size.\n\n"
            f"**Model:** {meta.get('obj5_model', 'HistGradientBoosting')}  \n"
            f"**Accuracy:** {meta.get('obj5_accuracy', '—')}  \n"
            f"**ROC-AUC:** {meta.get('obj5_roc_auc', '—')}")

cols3 = st.columns(1)
with cols3[0]:
    st.info("### 🧠 Obj 6 — CV Deep Learning Classification\n"
            "Classifies a CV image as **Dev** or **Data** domain using a **BiLSTM** trained on "
            "OCR-extracted text. Also detects **Senior / Junior** seniority via keyword analysis.\n\n"
            "**Model:** BiLSTM (bidirectional, 2 layers)  \n"
            "**Val Accuracy:** 76.67%  \n"
            "**Input:** CV image → Tesseract OCR → text sequence")

st.divider()

# ── Dataset overview ──────────────────────────────────────────────────────────
st.subheader("Dataset Overview")
col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Job Categories", len(meta.get("job_categories", [])))
col_b.metric("Top Skills Tracked", len(meta.get("top_skills", [])))
col_c.metric("Countries Indexed", len(meta.get("countries", [])))
col_d.metric("Schedule Types", len(meta.get("schedule_types", [])))

with st.expander("Top 25 Skills in Dataset"):
    skills = meta.get("top_skills", [])
    skill_cols = st.columns(5)
    for i, skill in enumerate(skills):
        skill_cols[i % 5].markdown(f"- `{skill}`")

with st.expander("Job Categories"):
    cats = meta.get("job_categories", [])
    cat_cols = st.columns(4)
    for i, cat in enumerate(cats):
        cat_cols[i % 4].markdown(f"- {cat}")
