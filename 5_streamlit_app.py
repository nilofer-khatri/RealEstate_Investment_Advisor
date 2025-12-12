# src/5_streamlit_app.py
"""
Streamlit app for Real Estate Investment Assistant (single-file).
Place under src/ and run with:
    streamlit run src/5_streamlit_app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import mlflow
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Real Estate Investment Assistant", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Data" / "cleaned_india_housing_prices.csv"
MODEL_DIR = ROOT / "models"

# ---------------------------
# Helpers: load data & models
# ---------------------------
@st.cache_data(ttl=3600)
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    # ensure numeric columns where expected
    numeric_cols = ["Price_in_Lakhs", "Size_in_SqFt", "Price_per_SqFt", "BHK"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # ensure Amenities_count exists (compute if missing)
    if "Amenities_count" not in df.columns or not pd.api.types.is_numeric_dtype(df["Amenities_count"]):
        df["Amenities_count"] = df.get("Amenities", "").fillna("").astype(str).apply(
            lambda s: 0 if s.strip() == "" else len([a for a in s.split(",") if a.strip() != ""])
        )
    # fill tiny missing values for safety (won't modify original upstream data file)
    df = df.fillna({"City": "Unknown", "Locality": "Unknown", "Property_Type": "Unknown",
                    "Furnished_Status": "Unknown", "Availability_Status": "Unknown",
                    "Owner_Type": "Unknown", "Facing": "Unknown"})
    return df

@st.cache_resource
def load_model_joblib(path: Path):
    try:
        return joblib.load(path)
    except Exception:
        return None

@st.cache_resource
def load_model_mlflow(uri: str):
    try:
        return mlflow.sklearn.load_model(uri)
    except Exception:
        return None

def load_any_model(preferred_names):
    """Try multiple model names/paths. Return (model, source_string) or (None, None)."""
    for name in preferred_names:
        # try joblib files
        for ext in (".pkl", ".joblib"):
            p = MODEL_DIR / f"{name}{ext}"
            if p.exists():
                m = load_model_joblib(p)
                if m is not None:
                    return m, str(p)
        # try mlflow registry stages
        for stage in ("Staging", "Production"):
            uri = f"models:/{name}/{stage}"
            m = load_model_mlflow(uri)
            if m is not None:
                return m, uri
    return None, None

# ---------------------------
# Feature importance (best-effort)
# ---------------------------
def extract_feature_importance(pipeline):
    try:
        # Expect pipeline with steps: ("pre", ColumnTransformer), ("est", estimator)
        if not hasattr(pipeline, "named_steps"):
            return None
        pre = pipeline.named_steps.get("pre") or pipeline.named_steps.get("preprocessor")
        # find estimator step (last)
        est = None
        for step_name in reversed(list(pipeline.named_steps.keys())):
            if step_name not in ("pre", "preprocessor"):
                est = pipeline.named_steps[step_name]
                break
        if est is None:
            return None

        # try to get feature names from preprocessor
        try:
            feature_names = pre.get_feature_names_out()
        except Exception:
            # best-effort: return numeric importances by index if available
            feature_names = None

        # get importances
        if hasattr(est, "feature_importances_"):
            imp = est.feature_importances_
        elif hasattr(est, "coef_"):
            coef = est.coef_
            if coef.ndim == 1:
                imp = np.abs(coef)
            else:
                imp = np.mean(np.abs(coef), axis=0)
        else:
            return None

        if feature_names is None or len(feature_names) != len(imp):
            # return top indices
            series = pd.Series(imp).nlargest(20).reset_index()
            series.columns = ["feature_index", "importance"]
            return series
        else:
            fi = pd.Series(imp, index=feature_names).sort_values(ascending=False)
            return fi.reset_index().rename(columns={"index":"feature", 0:"importance"})
    except Exception:
        return None

# ---------------------------
# Load data & models
# ---------------------------
df = load_data()

# Try probable model names (tailor these names to your saved pipelines)
clf_model, clf_src = load_any_model(["pipe_random_forest", "pipe_logistic", "pipe_rf", "pipe_xgboost"])
reg_model, reg_src = load_any_model(["pipe_random_forest_regressor", "pipe_linear_regression", "pipe_rf_regressor", "pipe_xgb_reg"])

# UI: sidebar messages (concise)
st.sidebar.markdown("### Model status")
if clf_model:
    st.sidebar.success(f"Classifier loaded: {Path(clf_src).name}")
else:
    st.sidebar.warning("Classifier not found — classification disabled")

if reg_model:
    st.sidebar.success(f"Regressor loaded: {Path(reg_src).name}")
else:
    st.sidebar.warning("Regressor not found — regression disabled")

# ---------------------------
# Sidebar filters
# ---------------------------
st.sidebar.header("Filter dataset (quick EDA)")
with st.sidebar.form("filters"):
    city_options = ["All"] + sorted(df["City"].dropna().unique().tolist())
    city_sel = st.selectbox("City", city_options, index=0)
    bhk_values = sorted(df["BHK"].dropna().unique().astype(int).tolist())
    bhk_min_default = bhk_values[0] if bhk_values else 1
    bhk_max_default = bhk_values[min(2, len(bhk_values)-1)] if bhk_values else 3
    bhk_min, bhk_max = st.select_slider("BHK range", options=bhk_values if bhk_values else [1,2,3], value=(bhk_min_default, bhk_max_default))
    min_price, max_price = float(df["Price_in_Lakhs"].min()), float(df["Price_in_Lakhs"].max())
    price_sel = st.slider("Price (Lakhs) range", min_value=min_price, max_value=max_price, value=(min_price, max_price))
    st.form_submit_button("Apply filters")

# apply filters
df_filtered = df.copy()
if city_sel != "All":
    df_filtered = df_filtered[df_filtered["City"] == city_sel]
if "BHK" in df_filtered.columns:
    df_filtered = df_filtered[(df_filtered["BHK"] >= bhk_min) & (df_filtered["BHK"] <= bhk_max)]
df_filtered = df_filtered[(df_filtered["Price_in_Lakhs"] >= price_sel[0]) & (df_filtered["Price_in_Lakhs"] <= price_sel[1])]

# header metrics
st.title("🏠 Real Estate Investment Assistant")
col1, col2, col3 = st.columns(3)
col1.metric("Total Properties", f"{len(df):,}")
col2.metric("Filtered", f"{len(df_filtered):,}")
col3.metric("Cities", f"{df['City'].nunique()}")

# ---------------------------
# Single property form
# ---------------------------
st.header("🔎 Single property prediction")
with st.form("predict_form"):
    left, mid, right = st.columns([1.5, 1, 1])
    with left:
        city = st.selectbox("City", options=sorted(df["City"].dropna().unique().tolist()), index=0)
        # ensure locality list not empty
        localities = sorted(df[df["City"]==city]["Locality"].dropna().unique().tolist())
        if not localities:
            localities = sorted(df["Locality"].dropna().unique().tolist())
        locality = st.selectbox("Locality", options=localities)
        property_type = st.selectbox("Property Type", options=sorted(df["Property_Type"].dropna().unique().tolist()))
        bhk = st.selectbox("BHK", options=sorted(df["BHK"].dropna().unique().astype(int).tolist()), index=0)
        size = st.number_input("Size (SqFt)", value=float(df["Size_in_SqFt"].median()), min_value=10.0)
    with mid:
        price = st.number_input("Price (Lakhs)", value=float(df["Price_in_Lakhs"].median()), min_value=0.0)
        furnished = st.selectbox("Furnished Status", options=sorted(df["Furnished_Status"].dropna().unique().tolist()))
        availability = st.selectbox("Availability Status", options=sorted(df["Availability_Status"].dropna().unique().tolist()))
        owner_type = st.selectbox("Owner Type", options=sorted(df["Owner_Type"].dropna().unique().tolist()))
    with right:
        facing = st.selectbox("Facing", options=sorted(df["Facing"].dropna().unique().tolist()))
        # safe default for amenities_count
        if "Amenities_count" in df.columns and pd.api.types.is_numeric_dtype(df["Amenities_count"]):
            default_amenities_median = int(df["Amenities_count"].median())
        else:
            # compute fallback
            tmp = df.get("Amenities", "").fillna("").astype(str).apply(lambda s: 0 if s.strip()=="" else len([a for a in s.split(",") if a.strip()!=""]))
            default_amenities_median = int(tmp.median()) if len(tmp)>0 else 0
        amenities_count = st.number_input("Amenities count", value=default_amenities_median, min_value=0)
        nearby_schools = st.number_input("Nearby Schools", value=int(df["Nearby_Schools"].median()) if "Nearby_Schools" in df.columns else 0, min_value=0)
        nearby_hospitals = st.number_input("Nearby Hospitals", value=int(df["Nearby_Hospitals"].median()) if "Nearby_Hospitals" in df.columns else 0, min_value=0)
    submitted = st.form_submit_button("Predict")

# build input row matching df columns (safe)
def build_input_row():
    cols = [c for c in df.columns if c not in ("Good_Investment", "Future_Price_5Y")]
    row = {c: np.nan for c in cols}
    mapping = {
        "City": city,
        "Locality": locality,
        "Property_Type": property_type,
        "BHK": bhk,
        "Size_in_SqFt": size,
        "Price_in_Lakhs": price,
        "Furnished_Status": furnished,
        "Availability_Status": availability,
        "Owner_Type": owner_type,
        "Facing": facing,
        "Amenities_count": amenities_count,
        "Nearby_Schools": nearby_schools,
        "Nearby_Hospitals": nearby_hospitals
    }
    for k, v in mapping.items():
        if k in row:
            row[k] = v
    # set sensible defaults for numeric columns
    for c in row:
        if pd.isna(row[c]):
            if c in df.select_dtypes(include=[np.number]).columns:
                row[c] = float(df[c].median())
            else:
                row[c] = "Unknown"
    return pd.DataFrame([row])[cols]

if submitted:
    input_df = build_input_row()
    st.subheader("Input details")
    st.dataframe(input_df.T)

    # classification
    if clf_model is not None:
        try:
            prob = clf_model.predict_proba(input_df)[:, 1][0]
            lab = clf_model.predict(input_df)[0]
            st.success(f"Good Investment? {'YES' if int(lab)==1 else 'NO'} (confidence {prob:.2f})")
        except Exception as e:
            st.error("Classifier prediction failed: " + str(e))
    else:
        st.info("Classifier not available.")

    # regression
    if reg_model is not None:
        try:
            pred_val = reg_model.predict(input_df)[0]
            st.info(f"Estimated Future Price (5 years): {pred_val:,.2f} Lakhs")
        except Exception as e:
            st.error("Regressor prediction failed: " + str(e))
    else:
        st.info("Regressor not available.")

    # feature importance (best-effort)
    if clf_model is not None:
        fi = extract_feature_importance(clf_model)
        if fi is not None:
            st.subheader("Top feature importances (classifier)")
            st.dataframe(fi.head(10))
            fig, ax = plt.subplots(figsize=(6,3))
            if "feature" in fi.columns:
                sns.barplot(x="importance", y="feature", data=fi.head(10), ax=ax)
            else:
                sns.barplot(x="importance", y="feature_index", data=fi.head(10), ax=ax)
            st.pyplot(fig)
        else:
            st.info("Feature importances not available for this classifier.")

    if reg_model is not None:
        fi2 = extract_feature_importance(reg_model)
        if fi2 is not None:
            st.subheader("Top feature importances (regressor)")
            st.dataframe(fi2.head(10))
            fig2, ax2 = plt.subplots(figsize=(6,3))
            if "feature" in fi2.columns:
                sns.barplot(x="importance", y="feature", data=fi2.head(10), ax=ax2)
            else:
                sns.barplot(x="importance", y="feature_index", data=fi2.head(10), ax=ax2)
            st.pyplot(fig2)
        else:
            st.info("Feature importances not available for this regressor.")

# ---------------------------
# Visual insights (main area)
# ---------------------------
st.header("📊 Visual Insights")

# 1. Median price per sqft by city (top N)
st.subheader("Median Price per SqFt by City")
city_pivot = df.groupby("City")["Price_per_SqFt"].median().sort_values(ascending=False)
top_n = min(40, len(city_pivot))
city_plot = city_pivot.head(top_n)
fig, ax = plt.subplots(figsize=(10, max(1.5, 0.25 * top_n)))
sns.barplot(x=city_plot.values, y=city_plot.index, ax=ax)
ax.set_xlabel("Median Price per SqFt")
ax.set_ylabel("City")
ax.tick_params(labelsize=9)
plt.tight_layout()
st.pyplot(fig)

# 2. Top 5 localities by average price
st.subheader("Top 5 localities by average price")
top5 = df.groupby("Locality")["Price_in_Lakhs"].mean().sort_values(ascending=False).head(5)
fig2, ax2 = plt.subplots(figsize=(8,3))
sns.lineplot(x=top5.index, y=top5.values, marker="o", ax=ax2)
ax2.set_ylabel("Average Price (Lakhs)")
ax2.set_xlabel("Locality")
plt.tight_layout()
st.pyplot(fig2)

# 3. Size vs Price (hexbin)
st.subheader("Size vs Price (hexbin density)")
fig3, ax3 = plt.subplots(figsize=(10,5))
# ensure numeric and drop NA
x = pd.to_numeric(df["Size_in_SqFt"], errors="coerce")
y = pd.to_numeric(df["Price_in_Lakhs"], errors="coerce")
mask = x.notna() & y.notna()
hb = ax3.hexbin(x[mask].values, y[mask].values, gridsize=40, cmap="Blues", mincnt=1)
cbar = fig3.colorbar(hb, ax=ax3)
cbar.set_label("count")
ax3.set_xlabel("Size (SqFt)")
ax3.set_ylabel("Price (Lakhs)")
plt.tight_layout()
st.pyplot(fig3)

# 4. Sample filtered table
st.subheader("Sample of filtered data")
n_show = min(50, len(df_filtered))
if n_show > 0:
    st.dataframe(df_filtered.sample(n_show, random_state=42).reset_index(drop=True))
else:
    st.write("No rows match the filters.")

st.markdown("---")
st.write("Tips: if models are not loaded check the `models/` folder for saved pipelines (.pkl/.joblib). "
         "This app expects pipelines that include preprocessing (ColumnTransformer) + estimator so a single `predict()` call works.")
