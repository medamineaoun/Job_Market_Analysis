"""
train.py — Run once before launching the Streamlit app.
Loads data_jobs.csv, trains all 5 ML objectives, and saves artifacts to artifacts/.

Usage:
    python train.py

Estimated runtime: 3-8 minutes depending on hardware.
"""

import ast
import json
import os
import warnings
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
os.makedirs("artifacts", exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# DATA LOADING & PREPROCESSING  (mirrors the notebook exactly)
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  Job ML Analysis — Training All Objectives")
print("=" * 60)
print("\n[Step 1] Loading and cleaning data...")

df_raw = pd.read_csv("data_jobs.csv")
print(f"  Raw shape: {df_raw.shape}")

df = df_raw.copy()

# Deduplicate
before = len(df)
df = df.drop_duplicates(
    subset=["job_title", "company_name", "job_location", "job_posted_date"],
    keep="first",
).reset_index(drop=True)
print(f"  Duplicates removed: {before - len(df)} | Remaining: {len(df)}")


def parse_skills(s):
    if isinstance(s, list):
        return s
    if pd.isna(s) or s in ("", "[]"):
        return []
    try:
        result = ast.literal_eval(s)
        return result if isinstance(result, list) else []
    except (ValueError, SyntaxError):
        return []


df["job_skills"] = df["job_skills"].apply(parse_skills)
df["skill_count"] = df["job_skills"].apply(len)

df["job_schedule_type"].fillna("Full-time", inplace=True)
df["job_country"].fillna("Unknown", inplace=True)
df["company_name"].fillna("Unknown", inplace=True)

for col in ["job_work_from_home", "job_no_degree_mention", "job_health_insurance"]:
    df[col] = df[col].fillna(False).astype(int)

df["job_posted_date"] = pd.to_datetime(df["job_posted_date"], errors="coerce")
df["job_month"] = df["job_posted_date"].dt.month.fillna(0).astype(int)


def extract_experience(title):
    t = str(title).lower()
    if any(k in t for k in ("senior", "lead", "principal", "staff", "director", "head")):
        return 3
    elif any(k in t for k in ("junior", "entry", "jr", "intern", "associate")):
        return 1
    return 2


df["experience_level"] = df["job_title"].apply(extract_experience)

TITLE_MERGE = {
    "Senior Data Analyst": "Data Analyst",
    "Senior Data Engineer": "Data Engineer",
    "Senior Data Scientist": "Data Scientist",
}
df["job_category"] = df["job_title_short"].replace(TITLE_MERGE)

# Top 25 skills
all_skills_flat = [s.lower() for skills in df["job_skills"] for s in skills]
skill_freq = Counter(all_skills_flat)
TOP_SKILLS = [s for s, _ in skill_freq.most_common(25)]

for skill in TOP_SKILLS:
    col_name = f'skill_{skill.replace(" ", "_").replace("-", "_").replace("/", "_")}'
    df[col_name] = df["job_skills"].apply(
        lambda x, sk=skill: int(sk in [s.lower() for s in x])
    )

SKILL_COLS = [c for c in df.columns if c.startswith("skill_") and c != "skill_count"]
print(f"  Top 25 skills: {TOP_SKILLS}")
print(f"  Skill columns: {len(SKILL_COLS)}")

# IQR outlier removal on salary
if "salary_year_avg" in df.columns:
    sv = df["salary_year_avg"].dropna()
    Q1, Q3 = sv.quantile(0.25), sv.quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    df.loc[
        (df["salary_year_avg"] < lower) | (df["salary_year_avg"] > upper),
        "salary_year_avg",
    ] = np.nan
    print(f"  Salary outliers removed (kept ${lower:,.0f} – ${upper:,.0f})")

print(f"  Final dataset shape: {df.shape}")

# Metadata dict — accumulated throughout training
metadata = {
    "top_skills": TOP_SKILLS,
    "skill_cols": SKILL_COLS,
    "job_categories": sorted(df["job_category"].dropna().unique().tolist()),
    "schedule_types": sorted(df["job_schedule_type"].dropna().unique().tolist()),
    "countries": sorted(df["job_country"].dropna().value_counts().head(40).index.tolist()),
}

# ──────────────────────────────────────────────────────────────────────────────
# OBJECTIVE 1 — Salary Band Prediction (Classification)
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Obj 1] Salary Band Prediction...")

salary_df = df.dropna(subset=["salary_year_avg"]).copy()
print(f"  Rows with salary: {len(salary_df)}")

q33 = float(salary_df["salary_year_avg"].quantile(0.33))
q66 = float(salary_df["salary_year_avg"].quantile(0.66))
metadata["salary_q33"] = q33
metadata["salary_q66"] = q66
print(f"  Bands: Low < ${q33:,.0f} | Medium ${q33:,.0f}–${q66:,.0f} | High > ${q66:,.0f}")


def make_salary_band(val):
    if val <= q33:
        return 0
    elif val <= q66:
        return 1
    return 2


salary_df["salary_band"] = salary_df["salary_year_avg"].apply(make_salary_band)

NUMERIC_FEAT_SAL = (
    ["skill_count", "experience_level", "job_month",
     "job_work_from_home", "job_no_degree_mention", "job_health_insurance"]
    + SKILL_COLS
)
CATEGORY_FEAT_SAL = ["job_category", "job_schedule_type", "job_country"]

X_sal = salary_df[NUMERIC_FEAT_SAL + CATEGORY_FEAT_SAL]
y_sal = salary_df["salary_band"]

X_sal_tr, X_sal_te, y_sal_tr, y_sal_te = train_test_split(
    X_sal, y_sal, test_size=0.2, random_state=RANDOM_STATE, stratify=y_sal
)

num_pipe_sal = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
cat_pipe_sal = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
prep_sal = ColumnTransformer([
    ("num", num_pipe_sal, NUMERIC_FEAT_SAL),
    ("cat", cat_pipe_sal, CATEGORY_FEAT_SAL),
])

pipeline_sal = Pipeline([
    ("preprocessor", prep_sal),
    ("selector", SelectKBest(f_classif, k=35)),
    ("model", HistGradientBoostingClassifier(
        random_state=RANDOM_STATE, max_iter=300, learning_rate=0.05,
        max_depth=6, min_samples_leaf=20,
    )),
])

pipeline_sal.fit(X_sal_tr, y_sal_tr)
y_pred_sal = pipeline_sal.predict(X_sal_te)

acc_sal = accuracy_score(y_sal_te, y_pred_sal)
f1_sal = f1_score(y_sal_te, y_pred_sal, average="weighted")
f1_mac = f1_score(y_sal_te, y_pred_sal, average="macro")
print(f"  Accuracy={acc_sal:.3f}  F1-weighted={f1_sal:.3f}  F1-macro={f1_mac:.3f}")

metadata["obj1_accuracy"] = round(acc_sal, 3)
metadata["obj1_f1_weighted"] = round(f1_sal, 3)
metadata["obj1_f1_macro"] = round(f1_mac, 3)
metadata["obj1_model"] = "HistGradientBoostingClassifier"

joblib.dump(pipeline_sal, "artifacts/pipeline_salary.pkl")
print("  Saved → artifacts/pipeline_salary.pkl")

# ──────────────────────────────────────────────────────────────────────────────
# OBJECTIVE 2 — Job Category Classification
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Obj 2] Job Category Classification...")

clf_df = df[df["skill_count"] > 0].copy()
SAMPLE_CLF = min(150_000, len(clf_df))
if len(clf_df) > SAMPLE_CLF:
    clf_df = clf_df.sample(n=SAMPLE_CLF, random_state=RANDOM_STATE).reset_index(drop=True)
print(f"  Training rows: {len(clf_df)}")

le_target = LabelEncoder()
y_clf = le_target.fit_transform(clf_df["job_category"])
metadata["clf_classes"] = le_target.classes_.tolist()

FEAT_CLF_NUM = (
    ["skill_count", "experience_level",
     "job_work_from_home", "job_no_degree_mention", "job_health_insurance"]
    + SKILL_COLS
)
FEAT_CLF_CAT = ["job_schedule_type"]

X_clf = clf_df[FEAT_CLF_NUM + FEAT_CLF_CAT]

X_clf_tr, X_clf_te, y_clf_tr, y_clf_te = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf
)

num_pipe_clf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
cat_pipe_clf = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
prep_clf = ColumnTransformer([
    ("num", num_pipe_clf, FEAT_CLF_NUM),
    ("cat", cat_pipe_clf, FEAT_CLF_CAT),
])

pipeline_clf = Pipeline([
    ("preprocessor", prep_clf),
    ("selector", SelectKBest(f_classif, k=25)),
    ("model", HistGradientBoostingClassifier(
        random_state=RANDOM_STATE, max_iter=300, learning_rate=0.05,
        max_depth=6, min_samples_leaf=20,
    )),
])

pipeline_clf.fit(X_clf_tr, y_clf_tr)
y_pred_clf = pipeline_clf.predict(X_clf_te)

acc_clf = accuracy_score(y_clf_te, y_pred_clf)
f1_clf = f1_score(y_clf_te, y_pred_clf, average="weighted")
f1_mac_clf = f1_score(y_clf_te, y_pred_clf, average="macro")
print(f"  Accuracy={acc_clf:.3f}  F1-weighted={f1_clf:.3f}  F1-macro={f1_mac_clf:.3f}")

metadata["obj2_accuracy"] = round(acc_clf, 3)
metadata["obj2_f1_weighted"] = round(f1_clf, 3)
metadata["obj2_f1_macro"] = round(f1_mac_clf, 3)
metadata["obj2_model"] = "HistGradientBoostingClassifier"

joblib.dump(pipeline_clf, "artifacts/pipeline_clf.pkl")
joblib.dump(le_target, "artifacts/label_encoder.pkl")
print("  Saved → artifacts/pipeline_clf.pkl + artifacts/label_encoder.pkl")

# ──────────────────────────────────────────────────────────────────────────────
# OBJECTIVE 3 — CV–Job Matching (no model training — uses vectorized Jaccard)
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Obj 3] Saving CV matching dataset...")

match_cols = [
    "job_title", "company_name", "job_location", "salary_year_avg",
    "job_category", "job_country", "job_skills", "job_work_from_home",
    "job_schedule_type",
]
available = [c for c in match_cols if c in df.columns]
df_match = df[available].copy()
joblib.dump(df_match, "artifacts/df_matching.pkl")
print(f"  Saved → artifacts/df_matching.pkl  ({len(df_match):,} rows)")

# ──────────────────────────────────────────────────────────────────────────────
# OBJECTIVE 4 — Job Market Clustering (K-Means + PCA visualisation)
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Obj 4] Job Market Clustering...")

FEAT_CLU = (
    ["skill_count", "job_work_from_home", "job_no_degree_mention",
     "job_health_insurance", "experience_level"]
    + SKILL_COLS[:10]
)

clu_df = df[df["skill_count"] > 0].copy()
if len(clu_df) > 50_000:
    clu_df = clu_df.sample(n=50_000, random_state=RANDOM_STATE).reset_index(drop=True)
print(f"  Clustering on {len(clu_df):,} rows, {len(FEAT_CLU)} features")

X_clu_raw = clu_df[FEAT_CLU].copy()

clu_prep = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
X_clu_s = clu_prep.fit_transform(X_clu_raw)

# Silhouette to choose optimal k (k=2..8)
print("  Selecting optimal k...")
best_k, best_sil = 3, -1.0
for k in range(2, 9):
    km_tmp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=5)
    lbl_tmp = km_tmp.fit_predict(X_clu_s)
    s = silhouette_score(X_clu_s, lbl_tmp, sample_size=10_000, random_state=RANDOM_STATE)
    print(f"    k={k}  silhouette={s:.4f}")
    if s > best_sil:
        best_sil, best_k = s, k

OPTIMAL_K = best_k
print(f"  Optimal k={OPTIMAL_K}  (silhouette={best_sil:.4f})")
metadata["optimal_k"] = OPTIMAL_K
metadata["km_silhouette"] = round(float(best_sil), 4)
metadata["obj4_model"] = f"KMeans(k={OPTIMAL_K})"

kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=RANDOM_STATE, n_init=10)
km_labels = kmeans.fit_predict(X_clu_s)
km_sil = silhouette_score(X_clu_s, km_labels, sample_size=10_000, random_state=RANDOM_STATE)
print(f"  Final silhouette={km_sil:.4f}")
metadata["km_silhouette"] = round(float(km_sil), 4)

clu_df = clu_df.copy()
clu_df["cluster_km"] = km_labels

# Cluster profiles
profile_cols = ["skill_count", "experience_level", "job_work_from_home"]
if "salary_year_avg" in clu_df.columns:
    profile_cols.append("salary_year_avg")

profile = clu_df.groupby("cluster_km")[profile_cols].mean().round(2)
rename_map = {
    "skill_count": "Avg Skills",
    "experience_level": "Avg Exp Level",
    "job_work_from_home": "Remote Rate",
    "salary_year_avg": "Avg Salary",
}
profile.rename(columns=rename_map, inplace=True)
profile["Remote Rate"] = (profile["Remote Rate"] * 100).round(1)
if "Avg Salary" not in profile.columns:
    profile["Avg Salary"] = 0.0


def label_cluster(row):
    median_sal = profile["Avg Salary"].median()
    median_skill = profile["Avg Skills"].median()
    if row["Avg Exp Level"] >= 2.5 and row["Avg Salary"] > median_sal:
        return "Senior High-Pay"
    elif row["Remote Rate"] > 50:
        return "Remote-First"
    elif row["Avg Skills"] > median_skill:
        return "Skill-Heavy"
    return "Entry/Mid Level"


profile["Label"] = profile.apply(label_cluster, axis=1)

# PCA 2-D for visualisation
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_clu_s)
pca_df = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "cluster": km_labels,
})

joblib.dump(clu_prep, "artifacts/clu_pipeline.pkl")
joblib.dump(kmeans, "artifacts/kmeans.pkl")
joblib.dump(pca, "artifacts/pca.pkl")
joblib.dump(pca_df, "artifacts/pca_df.pkl")
joblib.dump(profile, "artifacts/cluster_profiles.pkl")
joblib.dump(FEAT_CLU, "artifacts/feat_clu.pkl")
print("  Saved → clustering artifacts (clu_pipeline, kmeans, pca, pca_df, cluster_profiles)")

# ──────────────────────────────────────────────────────────────────────────────
# OBJECTIVE 5 — Recruitment Potential Prediction (Binary)
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Obj 5] Recruitment Potential Prediction...")

rec_df = df[df["skill_count"] > 0].copy()
REC_SAMPLE = min(150_000, len(rec_df))
if len(rec_df) > REC_SAMPLE:
    rec_df = rec_df.sample(n=REC_SAMPLE, random_state=RANDOM_STATE).reset_index(drop=True)
print(f"  Training rows: {len(rec_df)}")

FEAT_REC_NUM = (
    ["skill_count", "experience_level", "job_work_from_home", "job_no_degree_mention"]
    + SKILL_COLS
)
FEAT_REC_CAT = ["job_category", "job_schedule_type"]

X_rec = rec_df[FEAT_REC_NUM + FEAT_REC_CAT]
y_rec = rec_df["job_health_insurance"]

X_rec_tr, X_rec_te, y_rec_tr, y_rec_te = train_test_split(
    X_rec, y_rec, test_size=0.2, random_state=RANDOM_STATE, stratify=y_rec
)

num_pipe_rec = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
cat_pipe_rec = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
prep_rec = ColumnTransformer([
    ("num", num_pipe_rec, FEAT_REC_NUM),
    ("cat", cat_pipe_rec, FEAT_REC_CAT),
])

minority_ratio = float(y_rec.value_counts().min()) / len(y_rec)
print(f"  Class balance — minority={minority_ratio:.1%}")

if minority_ratio < 0.35:
    pipeline_rec = ImbPipeline([
        ("preprocessor", prep_rec),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", HistGradientBoostingClassifier(
            random_state=RANDOM_STATE, max_iter=300, learning_rate=0.05,
            max_depth=5, min_samples_leaf=30,
        )),
    ])
    print("  SMOTE applied (imbalanced classes)")
else:
    pipeline_rec = Pipeline([
        ("preprocessor", prep_rec),
        ("model", HistGradientBoostingClassifier(
            random_state=RANDOM_STATE, max_iter=300, learning_rate=0.05,
            max_depth=5, min_samples_leaf=30,
        )),
    ])

pipeline_rec.fit(X_rec_tr, y_rec_tr)
y_pred_rec = pipeline_rec.predict(X_rec_te)
y_prob_rec = pipeline_rec.predict_proba(X_rec_te)[:, 1]

acc_rec = accuracy_score(y_rec_te, y_pred_rec)
f1_rec = f1_score(y_rec_te, y_pred_rec, average="weighted")
prec_rec = precision_score(y_rec_te, y_pred_rec, zero_division=0)
rec_score = recall_score(y_rec_te, y_pred_rec, zero_division=0)
roc_rec = roc_auc_score(y_rec_te, y_prob_rec)
print(f"  Accuracy={acc_rec:.3f}  F1={f1_rec:.3f}  Precision={prec_rec:.3f}  Recall={rec_score:.3f}  ROC-AUC={roc_rec:.3f}")

metadata["obj5_accuracy"] = round(acc_rec, 3)
metadata["obj5_f1"] = round(f1_rec, 3)
metadata["obj5_precision"] = round(prec_rec, 3)
metadata["obj5_recall"] = round(rec_score, 3)
metadata["obj5_roc_auc"] = round(roc_rec, 3)
metadata["obj5_model"] = "HistGradientBoostingClassifier + SMOTE"

joblib.dump(pipeline_rec, "artifacts/pipeline_rec.pkl")
print("  Saved → artifacts/pipeline_rec.pkl")

# ──────────────────────────────────────────────────────────────────────────────
# SAVE METADATA
# ──────────────────────────────────────────────────────────────────────────────
with open("artifacts/metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print("\n" + "=" * 60)
print("  All artifacts saved to artifacts/")
print("=" * 60)
print(f"\n  Obj 1 Salary Band   — Accuracy: {metadata['obj1_accuracy']:.3f}")
print(f"  Obj 2 Job Category  — Accuracy: {metadata['obj2_accuracy']:.3f}")
print(f"  Obj 3 CV Matching   — No model (Jaccard similarity)")
print(f"  Obj 4 Clustering    — k={OPTIMAL_K}  Silhouette: {metadata['km_silhouette']:.4f}")
print(f"  Obj 5 Recruitment   — Accuracy: {metadata['obj5_accuracy']:.3f}  ROC-AUC: {metadata['obj5_roc_auc']:.3f}")
print("\nRun `streamlit run app.py` to launch the web app.")
