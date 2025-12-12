"""
src/preprocessing.py

Preprocessing for "india_housing_prices.csv" (Real Estate Investment Advisor project)

What this script does (safe, professional steps):
 - loads the CSV from data/
 - normalizes column names
 - drops duplicates
 - converts key columns to numeric types (without overwriting already correct derived columns)
 - fills missing values sensibly (median for numeric, 'Unknown' for categorical)
 - keeps existing Price_per_SqFt and Age_of_Property (cleans them, does NOT recreate)
 - creates simple rule-based target 'Good_Investment' (documented rule - can be changed)
 - creates regression target 'Future_Price_5Y' using a city growth-rate map
 - saves cleaned dataset to data/cleaned_india_housing_prices.csv

Adjust GROWTH_MAP if you have more accurate growth rates per city.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

# -------------------------
# Config
# -------------------------
ROOT = Path(__file__).resolve().parents[1]     # project root (script is src/)
INPUT_CSV = ROOT / "data" / "india_housing_prices.csv"
OUTPUT_CSV = ROOT / "data" / "cleaned_india_housing_prices.csv"
CURRENT_YEAR = 2025

# City annual growth rate map: adjust if you have better estimates
GROWTH_MAP = {
    "Mumbai": 0.10,
    "Bangalore": 0.12,
    "Pune": 0.09,
    "Ahmedabad": 0.08,
    "Delhi": 0.09,
    "Chennai": 0.08
}
DEFAULT_GROWTH = 0.07

# Logging config
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


# -------------------------
# Helpers
# -------------------------
def safe_read(path: Path) -> pd.DataFrame:
    if not path.exists():
        logging.error("Input file not found: %s", path)
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    logging.info("Loaded %s with shape %s", path.name, df.shape)
    return df


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def to_numeric_fill_median(df: pd.DataFrame, col: str) -> pd.Series:
    s = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
    median = s.median()
    s = s.fillna(median)
    return s


def get_growth_rate(city):
    if pd.isna(city):
        return DEFAULT_GROWTH
    c = str(city).strip()
    return GROWTH_MAP.get(c, DEFAULT_GROWTH)


# -------------------------
# Preprocessing pipeline
# -------------------------
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)

    # drop exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    logging.info("Dropped %d duplicate rows", before - len(df))

    # === Convert important numeric columns safely ===
    numeric_candidates = [
        "Price_in_Lakhs", "Size_in_SqFt", "Price_per_SqFt",
        "BHK", "Nearby_Schools", "Nearby_Hospitals", "Parking_Space",
        "Age_of_Property"
    ]

    for col in numeric_candidates:
        if col in df.columns:
            # don't assume it's properly typed; coerce then fill with median for modeling stability
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
        else:
            # create missing numeric columns as zeros (will be safe for pipelines)
            df[col] = 0

    # Replace improbable values (simple sanity)
    # Size: if <= 50 sqft treat as missing => fill with median
    df["Size_in_SqFt"] = df["Size_in_SqFt"].apply(lambda x: np.nan if (pd.isna(x) or x <= 50) else x)
    df["Size_in_SqFt"] = df["Size_in_SqFt"].fillna(df["Size_in_SqFt"].median())

    # Price: negative or zero -> set to NaN -> fill with median
    df["Price_in_Lakhs"] = df["Price_in_Lakhs"].apply(lambda x: np.nan if (pd.isna(x) or x <= 0) else x)
    df["Price_in_Lakhs"] = df["Price_in_Lakhs"].fillna(df["Price_in_Lakhs"].median())

    # Price_per_SqFt: dataset already has this column; clean it but DO NOT recompute
    if "Price_per_SqFt" in df.columns:
        df["Price_per_SqFt"] = pd.to_numeric(df["Price_per_SqFt"].astype(str).str.replace(",", ""), errors="coerce")
        # if there are NaNs here (rare), compute using Price_in_Lakhs / Size_in_SqFt
        mask_missing_pps = df["Price_per_SqFt"].isna()
        if mask_missing_pps.any():
            logging.info("Some Price_per_SqFt values missing -> computing them from Price_in_Lakhs and Size_in_SqFt for missing rows")
            df.loc[mask_missing_pps, "Price_per_SqFt"] = df.loc[mask_missing_pps, "Price_in_Lakhs"] / df.loc[mask_missing_pps, "Size_in_SqFt"]
        df["Price_per_SqFt"] = df["Price_per_SqFt"].fillna(df["Price_per_SqFt"].median())
    else:
        # if not present (just in case), create it
        logging.info("Price_per_SqFt not present -> creating it from Price_in_Lakhs and Size_in_SqFt")
        df["Price_per_SqFt"] = df["Price_in_Lakhs"] / df["Size_in_SqFt"]
        df["Price_per_SqFt"] = df["Price_per_SqFt"].fillna(df["Price_per_SqFt"].median())

    # Age_of_Property: dataset already has it; clean but do not overwrite using Year_Built
    if "Age_of_Property" in df.columns:
        df["Age_of_Property"] = pd.to_numeric(df["Age_of_Property"].astype(str).str.replace(",", ""), errors="coerce")
        # if negative or absurd, replace with median
        df["Age_of_Property"] = df["Age_of_Property"].apply(lambda x: np.nan if pd.isna(x) or x < 0 or x > 200 else x)
        df["Age_of_Property"] = df["Age_of_Property"].fillna(df["Age_of_Property"].median())
    else:
        # fallback: try to compute from Year_Built if present
        if "Year_Built" in df.columns:
            df["Year_Built"] = pd.to_numeric(df["Year_Built"].astype(str).str.replace(",", ""), errors="coerce")
            df["Age_of_Property"] = (CURRENT_YEAR - df["Year_Built"]).fillna(df["Year_Built"].median())
        else:
            df["Age_of_Property"] = df["Age_of_Property"].fillna(0)

    # === Categorical: fill missing with 'Unknown' ===
    categorical_cols = [
        "State", "City", "Locality", "Property_Type", "Furnished_Status",
        "Availability_Status", "Owner_Type", "Security", "Facing", "Amenities"
    ]
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str)
        else:
            df[col] = "Unknown"

    # Amenities_count (simple feature)
    if "Amenities" in df.columns:
        df["Amenities_count"] = df["Amenities"].astype(str).apply(lambda s: 0 if s.strip() == "" else len([a for a in s.split(",") if a.strip() != ""]))
    else:
        df["Amenities_count"] = 0

    # Nearby_Schools / Hospitals numeric fill
    if "Nearby_Schools" in df.columns:
        df["Nearby_Schools"] = pd.to_numeric(df["Nearby_Schools"], errors="coerce").fillna(0)
    else:
        df["Nearby_Schools"] = 0

    if "Nearby_Hospitals" in df.columns:
        df["Nearby_Hospitals"] = pd.to_numeric(df["Nearby_Hospitals"], errors="coerce").fillna(0)
    else:
        df["Nearby_Hospitals"] = 0

    # === Derived / target columns ===
    # 1) Good_Investment - rule-based label (documented, can be changed)
    # Rule used here (simple & interpretable):
    #   - cheaper than median price_per_sqft OR (BHK >= 3 AND availability == 'Available')
    #   - AND Age_of_Property <= 30 (prefer not-too-old)
    median_pps = df["Price_per_SqFt"].median()
    cond_price = df["Price_per_SqFt"] <= median_pps
    cond_bhk = (df["BHK"].fillna(0) >= 3) & (df["Availability_Status"].str.lower() == "available")
    cond_age = df["Age_of_Property"] <= 30

    df["Good_Investment"] = ((cond_price | cond_bhk) & cond_age).astype(int)

    # Safety: if the label is constant (rare), fall back to simple median rule (price only)
    if df["Good_Investment"].nunique() == 1:
        logging.warning("Good_Investment is constant; falling back to price-only rule.")
        df["Good_Investment"] = (df["Price_per_SqFt"] <= median_pps).astype(int)

    # 2) Future_Price_5Y - simple growth model using city growth rates
    df["growth_rate"] = df["City"].apply(get_growth_rate)
    df["Future_Price_5Y"] = df["Price_in_Lakhs"] * ((1 + df["growth_rate"]) ** 5)

    # final sanity fills for numeric columns
    numeric_cols_final = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols_final:
        df[col] = df[col].fillna(df[col].median())

    logging.info("Preprocessing finished. Final shape: %s", df.shape)
    return df


# -------------------------
# Main
# -------------------------
def main():
    df_raw = safe_read(INPUT_CSV)
    df_clean = preprocess(df_raw)
    # Save cleaned CSV
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(OUTPUT_CSV, index=False)
    logging.info("Saved cleaned dataset to %s", OUTPUT_CSV)
    # Print small summary
    print("\n--- Sample rows ---")
    print(df_clean.head(5).to_string(index=False))
    print("\n--- Good_Investment distribution ---")
    print(df_clean["Good_Investment"].value_counts(normalize=True))
    print("\n--- Future_Price_5Y stats ---")
    print(df_clean["Future_Price_5Y"].describe())


if __name__ == "__main__":
    main()
