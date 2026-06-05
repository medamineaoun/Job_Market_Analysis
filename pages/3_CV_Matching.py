"""
Objective 3 — CV–Job Matching
Matches user CV skills to the best job postings using weighted Jaccard similarity.
"""

import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="CV Matching", page_icon="🔍", layout="wide")

# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_data():
    df_match = joblib.load("artifacts/df_matching.pkl")
    with open("artifacts/metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return df_match, meta

try:
    df_match, meta = load_data()
except FileNotFoundError:
    st.error("Artifacts not found. Run `python train.py` first.")
    st.stop()

TOP_SKILLS = meta["top_skills"]

# ── Matching logic (mirrors notebook exactly) ──────────────────────────────────
def skill_match_score(cv_set: set, job_skills) -> float:
    job_set = {s.lower() for s in job_skills if isinstance(s, str)}
    if not job_set:
        return 0.0
    intersection = len(cv_set & job_set)
    coverage     = intersection / len(job_set)
    union        = len(cv_set | job_set)
    jaccard      = intersection / union if union else 0.0
    return round(0.7 * coverage + 0.3 * jaccard, 4)


@st.cache_data
def cv_job_matching(cv_skills_list: list, top_n: int = 10,
                    filter_remote: bool = False,
                    filter_country: str = "All",
                    filter_category: str = "All") -> pd.DataFrame:
    cv_set = {s.strip().lower() for s in cv_skills_list if isinstance(s, str) and s.strip()}
    df = df_match.copy()

    if filter_remote and "job_work_from_home" in df.columns:
        df = df[df["job_work_from_home"] == 1]
    if filter_country != "All" and "job_country" in df.columns:
        df = df[df["job_country"] == filter_country]
    if filter_category != "All" and "job_category" in df.columns:
        df = df[df["job_category"] == filter_category]

    if df.empty:
        return pd.DataFrame()

    scores  = df["job_skills"].apply(lambda jsk: skill_match_score(cv_set, jsk))
    top_idx = scores.nlargest(top_n).index

    result_cols = [c for c in ["job_title", "company_name", "job_location",
                                "salary_year_avg", "job_category", "job_country"] if c in df.columns]
    results = df.loc[top_idx, result_cols].copy()
    results["Match Score"] = scores.loc[top_idx].values
    results["Match Score"] = results["Match Score"].round(4)
    return results.sort_values("Match Score", ascending=False).reset_index(drop=True)

# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("🔍 Objective 3 — CV–Job Matching")
st.markdown(
    "Enter the skills from your CV. The system will score every job in the dataset "
    "using **weighted Jaccard similarity** and return the best matches."
)
st.caption("Formula: Score = 0.7 × Coverage + 0.3 × Jaccard  |  Range: 0 (no match) → 1 (perfect match)")

st.divider()

col_input, col_filters = st.columns([2, 1], gap="large")

with col_input:
    st.subheader("Your CV Skills")
    use_preset = st.toggle("Use quick-select (top skills)", value=True)

    if use_preset:
        selected_skills = st.multiselect(
            "Select your skills",
            options=TOP_SKILLS,
            default=TOP_SKILLS[:5] if len(TOP_SKILLS) >= 5 else TOP_SKILLS,
            help="Pick all skills you have",
        )
        custom_skills_raw = ""
    else:
        custom_skills_raw = st.text_area(
            "Type your skills (comma-separated)",
            placeholder="python, sql, machine learning, tableau, excel",
            height=120,
        )
        selected_skills = []

    top_n = st.slider("Number of results to show", 5, 30, 10)

with col_filters:
    st.subheader("Filters")
    filter_remote = st.checkbox("Remote / WFH only", value=False)

    countries_list = ["All"] + sorted(
        df_match["job_country"].dropna().unique().tolist()
    ) if "job_country" in df_match.columns else ["All"]
    filter_country = st.selectbox("Country", countries_list, index=0)

    categories_list = ["All"] + sorted(
        df_match["job_category"].dropna().unique().tolist()
    ) if "job_category" in df_match.columns else ["All"]
    filter_category = st.selectbox("Job Category", categories_list, index=0)

search_btn = st.button("Find Matching Jobs", type="primary", use_container_width=True)

st.divider()

# ── Results ────────────────────────────────────────────────────────────────────
if search_btn:
    if use_preset:
        all_skills = selected_skills
    else:
        all_skills = [s.strip() for s in custom_skills_raw.split(",") if s.strip()]

    if not all_skills:
        st.warning("Please enter at least one skill before searching.")
        st.stop()

    with st.spinner("Scoring all jobs..."):
        results = cv_job_matching(
            all_skills, top_n=top_n,
            filter_remote=filter_remote,
            filter_country=filter_country,
            filter_category=filter_category,
        )

    st.subheader(f"Top {len(results)} Matching Jobs")
    st.caption(f"CV skills used: {', '.join(f'`{s}`' for s in all_skills)}")

    if results.empty:
        st.info("No jobs found with the current filters. Try relaxing the filters.")
    else:
        # Score distribution
        fig = px.bar(
            results,
            x="Match Score",
            y=results.index.map(lambda i: f"{i+1}. {results.loc[i, 'job_title'][:40]}"),
            orientation="h",
            color="Match Score",
            color_continuous_scale="Teal",
            title="Match Score per Job",
            labels={"y": "Job"},
        )
        fig.update_layout(
            height=max(300, len(results) * 35 + 60),
            margin=dict(l=10, r=10, t=40, b=10),
            yaxis=dict(autorange="reversed"),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Results table
        display_df = results.copy()
        display_df.index = range(1, len(display_df) + 1)

        if "salary_year_avg" in display_df.columns:
            display_df["salary_year_avg"] = display_df["salary_year_avg"].apply(
                lambda x: f"${x:,.0f}" if pd.notna(x) else "N/A"
            )
            display_df.rename(columns={"salary_year_avg": "Salary (est.)"}, inplace=True)

        rename = {
            "job_title": "Job Title",
            "company_name": "Company",
            "job_location": "Location",
            "job_category": "Category",
            "job_country": "Country",
        }
        display_df.rename(columns={k: v for k, v in rename.items() if k in display_df.columns}, inplace=True)

        st.dataframe(
            display_df.style.background_gradient(subset=["Match Score"], cmap="Greens"),
            use_container_width=True,
        )

        # Skill coverage breakdown
        st.subheader("Skill Coverage Analysis")
        cv_set = {s.strip().lower() for s in all_skills}

        top5 = results.head(5)
        coverage_data = []
        for _, row in top5.iterrows():
            title = str(row.get("job_title", "—"))[:45]
            job_skills_raw = df_match.loc[
                df_match["job_title"] == row.get("job_title", ""), "job_skills"
            ]
            if not job_skills_raw.empty:
                job_set = {s.lower() for s in job_skills_raw.iloc[0] if isinstance(s, str)}
                matched  = cv_set & job_set
                missing  = job_set - cv_set
                coverage_data.append({
                    "Job": title,
                    "Matched Skills": len(matched),
                    "Missing Skills": len(missing),
                    "Matched List": ", ".join(sorted(matched)[:8]),
                    "Missing List": ", ".join(sorted(missing)[:8]),
                })

        if coverage_data:
            cov_df = pd.DataFrame(coverage_data)
            for i, r in cov_df.iterrows():
                with st.expander(f"#{i+1} {r['Job']}"):
                    cc1, cc2 = st.columns(2)
                    cc1.metric("Matched Skills", r["Matched Skills"])
                    cc2.metric("Missing Skills", r["Missing Skills"])
                    if r["Matched List"]:
                        st.markdown(f"**Your skills found:** {r['Matched List']}")
                    if r["Missing List"]:
                        st.markdown(f"**Skills to develop:** {r['Missing List']}")

st.divider()

with st.expander("How the Matching Score Works"):
    st.markdown("""
    The match score combines two metrics:

    | Component | Weight | Formula |
    |-----------|--------|---------|
    | **Coverage** | 70% | `|CV ∩ Job| / |Job|` — how many required skills you have |
    | **Jaccard** | 30% | `|CV ∩ Job| / |CV ∪ Job|` — symmetric overlap |

    **Score = 0.7 × Coverage + 0.3 × Jaccard**

    - Score **1.0** = perfect match (you have all required skills)
    - Score **0.0** = no overlap
    - Coverage is weighted higher because having the job's skills matters more than having extra skills
    """)
