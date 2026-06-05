"""
Objective 4 — Job Market Clustering
Visualises K-Means clusters via PCA and profiles each cluster.
Also predicts which cluster a new job belongs to.
"""

import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Job Clustering", page_icon="🗂️", layout="wide")

# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    clu_pipeline  = joblib.load("artifacts/clu_pipeline.pkl")
    kmeans        = joblib.load("artifacts/kmeans.pkl")
    pca           = joblib.load("artifacts/pca.pkl")
    pca_df        = joblib.load("artifacts/pca_df.pkl")
    profiles      = joblib.load("artifacts/cluster_profiles.pkl")
    feat_clu      = joblib.load("artifacts/feat_clu.pkl")
    with open("artifacts/metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return clu_pipeline, kmeans, pca, pca_df, profiles, feat_clu, meta

try:
    clu_pipeline, kmeans, pca, pca_df, profiles, feat_clu, meta = load_artifacts()
except FileNotFoundError:
    st.error("Artifacts not found. Run `python train.py` first.")
    st.stop()

TOP_SKILLS   = meta["top_skills"]
SKILL_COLS   = meta["skill_cols"]
OPTIMAL_K    = meta["optimal_k"]
SILHOUETTE   = meta["km_silhouette"]

CLUSTER_COLORS = px.colors.qualitative.Plotly

# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("🗂️ Objective 4 — Job Market Clustering")
st.markdown(
    "K-Means groups job postings into **"
    + str(OPTIMAL_K)
    + " distinct market segments** based on required skills, experience level, "
    "and job attributes. PCA reduces the feature space to 2D for visualisation."
)

st.divider()

# ── KPI row ───────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Algorithm", "K-Means")
c2.metric("Optimal k", OPTIMAL_K)
c3.metric("Silhouette Score", f"{SILHOUETTE:.4f}")
c4.metric("Features Used", len(feat_clu))

st.divider()

tab_viz, tab_profiles, tab_predict = st.tabs(
    ["📈 Cluster Visualisation", "📋 Cluster Profiles", "🔮 Predict My Cluster"]
)

# ── TAB 1 — Visualisation ─────────────────────────────────────────────────────
with tab_viz:
    st.subheader("PCA 2-D Scatter Plot — K-Means Clusters")
    st.caption(
        "Each point is a job posting. PCA reduces all features to 2 principal components. "
        "Colour = cluster assignment."
    )

    pca_plot = pca_df.copy()
    pca_plot["Cluster"] = pca_plot["cluster"].astype(str).apply(lambda x: f"Cluster {x}")

    # Subsample for performance (max 15 000 points in plot)
    if len(pca_plot) > 15_000:
        pca_plot = pca_plot.sample(n=15_000, random_state=42)

    fig = px.scatter(
        pca_plot,
        x="PC1",
        y="PC2",
        color="Cluster",
        opacity=0.45,
        title=f"K-Means Clusters (k={OPTIMAL_K}) — PCA Projection",
        labels={"PC1": "Principal Component 1", "PC2": "Principal Component 2"},
        color_discrete_sequence=CLUSTER_COLORS,
    )
    fig.update_traces(marker_size=3)
    fig.update_layout(height=550, legend_title_text="Cluster")
    st.plotly_chart(fig, use_container_width=True)

    # Cluster size bar chart
    cluster_counts = pca_df["cluster"].value_counts().sort_index()
    fig2 = px.bar(
        x=[f"Cluster {i}" for i in cluster_counts.index],
        y=cluster_counts.values,
        color=[f"Cluster {i}" for i in cluster_counts.index],
        color_discrete_sequence=CLUSTER_COLORS,
        title="Number of Job Postings per Cluster",
        labels={"x": "Cluster", "y": "Count"},
        text_auto=True,
    )
    fig2.update_layout(showlegend=False, height=320)
    st.plotly_chart(fig2, use_container_width=True)

# ── TAB 2 — Profiles ─────────────────────────────────────────────────────────
with tab_profiles:
    st.subheader("Cluster Profiles")
    st.markdown(
        "Each cluster is characterised by the average values of key features. "
        "Auto-labels are assigned based on distinguishing attributes."
    )

    display_profiles = profiles.copy()
    display_profiles.index = [f"Cluster {i}" for i in display_profiles.index]

    # Colour-coded metric cards
    cols = st.columns(OPTIMAL_K)
    for i, (idx, row) in enumerate(display_profiles.iterrows()):
        color = CLUSTER_COLORS[i % len(CLUSTER_COLORS)]
        with cols[i]:
            st.markdown(
                f"""
                <div style="border-left:5px solid {color}; padding:10px 14px;
                            border-radius:6px; background:{color}15; margin-bottom:8px;">
                  <strong>{idx}</strong><br>
                  <span style="font-size:1.1em; color:{color};">
                    <b>{row.get('Label', '—')}</b>
                  </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.metric("Avg Skills", f"{row.get('Avg Skills', 0):.1f}")
            st.metric("Avg Exp Level", f"{row.get('Avg Exp Level', 0):.2f}")
            st.metric("Remote Rate", f"{row.get('Remote Rate', 0):.1f}%")
            if row.get("Avg Salary", 0) > 0:
                st.metric("Avg Salary", f"${row.get('Avg Salary', 0):,.0f}")

    st.divider()

    # Full profile table
    st.markdown("**Full Profile Table**")
    style_df = display_profiles.drop(columns=["Label"], errors="ignore")
    st.dataframe(
        style_df.style.background_gradient(cmap="Blues", axis=0),
        use_container_width=True,
    )

    # Heatmap
    fig3 = go.Figure(go.Heatmap(
        z=style_df.values,
        x=style_df.columns.tolist(),
        y=list(display_profiles.index),
        colorscale="YlOrRd",
        text=[[f"{v:.2f}" for v in row] for row in style_df.values],
        texttemplate="%{text}",
        showscale=True,
    ))
    fig3.update_layout(
        title="Cluster Feature Heatmap (raw values)",
        height=max(200, OPTIMAL_K * 60 + 100),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig3, use_container_width=True)

# ── TAB 3 — Predict Cluster ───────────────────────────────────────────────────
with tab_predict:
    st.subheader("Predict Cluster for a New Job")
    st.markdown("Enter job attributes to find which market segment it belongs to.")

    pc1, pc2 = st.columns(2)
    with pc1:
        p_skill_count = st.slider("Number of Required Skills", 0, 20, 5)
        p_exp_level   = st.select_slider(
            "Experience Level",
            options=[1, 2, 3],
            value=2,
            format_func=lambda x: {1: "Junior", 2: "Mid", 3: "Senior"}[x],
        )
        p_remote   = st.checkbox("Remote / WFH", value=False, key="clust_remote")
        p_no_deg   = st.checkbox("No Degree Mention", value=False, key="clust_nodeg")
        p_insur    = st.checkbox("Health Insurance", value=False, key="clust_ins")
    with pc2:
        st.markdown("**Skills (top 10 used for clustering)**")
        p_skills = st.multiselect(
            "Select skills",
            options=TOP_SKILLS[:10],
            default=[],
            key="clust_skills",
        )

    predict_cluster_btn = st.button(
        "Predict Cluster", type="primary", use_container_width=True, key="clust_btn"
    )

    if predict_cluster_btn:
        skill_vals = {col: 0 for col in feat_clu if col.startswith("skill_")}
        for skill in p_skills:
            col_name = f'skill_{skill.replace(" ", "_").replace("-", "_").replace("/", "_")}'
            if col_name in skill_vals:
                skill_vals[col_name] = 1

        row = {
            "skill_count":           p_skill_count,
            "job_work_from_home":    int(p_remote),
            "job_no_degree_mention": int(p_no_deg),
            "job_health_insurance":  int(p_insur),
            "experience_level":      p_exp_level,
        }
        row.update(skill_vals)

        ordered_cols = feat_clu
        X_new = pd.DataFrame([row]).reindex(columns=ordered_cols, fill_value=0)

        X_new_scaled = clu_pipeline.transform(X_new)
        cluster_id   = kmeans.predict(X_new_scaled)[0]
        label        = profiles.loc[cluster_id, "Label"] if cluster_id in profiles.index else "—"

        # Distances to all centroids
        distances  = np.linalg.norm(kmeans.cluster_centers_ - X_new_scaled, axis=1)
        confidence = 1.0 - (distances[cluster_id] / distances.sum())

        color = CLUSTER_COLORS[cluster_id % len(CLUSTER_COLORS)]
        st.markdown(
            f"""
            <div style="background:{color}22; border-left:6px solid {color};
                        border-radius:8px; padding:20px; margin:16px 0;">
              <h2 style="color:{color}; margin:0;">Cluster {cluster_id} — {label}</h2>
              <p style="margin:4px 0 0; color:#555;">
                Confidence: <strong>{confidence:.1%}</strong>
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Profile of predicted cluster
        if cluster_id in profiles.index:
            prof = profiles.loc[cluster_id]
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Avg Skills (cluster)", f"{prof.get('Avg Skills', 0):.1f}")
            r2.metric("Avg Exp Level (cluster)", f"{prof.get('Avg Exp Level', 0):.2f}")
            r3.metric("Remote Rate (cluster)", f"{prof.get('Remote Rate', 0):.1f}%")
            if prof.get("Avg Salary", 0) > 0:
                r4.metric("Avg Salary (cluster)", f"${prof.get('Avg Salary', 0):,.0f}")

        # Distance bar chart
        dist_fig = px.bar(
            x=[f"Cluster {i}" for i in range(len(distances))],
            y=distances,
            color=[f"Cluster {i}" for i in range(len(distances))],
            color_discrete_sequence=CLUSTER_COLORS,
            title="Distance to Each Cluster Centroid (lower = closer)",
            labels={"x": "Cluster", "y": "Distance"},
            text_auto=".2f",
        )
        dist_fig.update_layout(showlegend=False, height=300)
        st.plotly_chart(dist_fig, use_container_width=True)

st.divider()

with st.expander("Model Information"):
    c1, c2 = st.columns(2)
    c1.metric("Silhouette Score", f"{SILHOUETTE:.4f}")
    c2.metric("Optimal k", OPTIMAL_K)
    st.markdown(f"""
**Features used ({len(feat_clu)} total):**
- `skill_count`, `job_work_from_home`, `job_no_degree_mention`,
  `job_health_insurance`, `experience_level`, + top 10 skill indicators

**Pipeline:** Median imputation → StandardScaler → KMeans(k={OPTIMAL_K})

**k selection:** Silhouette score over k=2..8, argmax chosen automatically

**Visualisation:** PCA(2 components) applied to scaled feature matrix
""")
