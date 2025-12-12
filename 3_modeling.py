# CLASSIFICATION MODEL (TARGET: Good_Investment)

import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import os

#Path

ROOT = Path(__file__).resolve().parents[1]
DATA_IN = ROOT / "DATA" / "cleaned_india_housing_prices.csv"
REPORT_DIR = ROOT / "Reports" / "Model_Reports"
MODEL_DIR = ROOT / "models" 
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# LOAD
print("Loading:", DATA_IN)
df = pd.read_csv(DATA_IN)
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# -------------------------
# Basic feature selection
# -------------------------
# Drop identifiers and any columns you don't want as features
drop_cols = ["ID"] if "ID" in df.columns else []
# ensure target columns exist
if "Good_Investment" not in df.columns or "Future_Price_5Y" not in df.columns:
    raise ValueError("Required target columns missing: Good_Investment or Future_Price_5Y")

# Features to use: all except targets + drop_cols
X_all = df.drop(columns=drop_cols + ["Good_Investment", "Future_Price_5Y"])
y_clf = df["Good_Investment"]
y_reg = df["Future_Price_5Y"]

#1_Train-Test Split
from sklearn.model_selection import train_test_split
X_train_full, X_test_full, y_clf_train, y_clf_test, y_reg_train, y_reg_test = train_test_split(
   X_all, y_clf, y_reg, test_size=0.2, random_state=42
)

# Preprocessing Pipeline
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

#Identify numeric and categorical columns
numeric_cols = X_all.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X_all.select_dtypes(include=['object', 'category']).columns.tolist()

print("Numeric_cols:", numeric_cols)
print("Categorical_cols:", cat_cols)

#Numeric pipelines: median impute + scale
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy='median')),
    ("scaler", StandardScaler())
])

#Categorical Pipeline: fill missing with unknown then one hot encode
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy='constant', fill_value='Unknown')),
    ("onehot", OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, cat_cols)
], remainder='drop')

#Helper: Save figure
def save_fig(fig, name):
    path = REPORT_DIR / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("Saved:", path)

#Part A: Classification (Good_Investment)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier 

#Build Pipelines
pipe_log = Pipeline(steps=[("pre", preprocessor), ("clf", LogisticRegression(max_iter=1000))])
pipe_rf = Pipeline(steps=[("pre", preprocessor), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))])
pipe_xgb = Pipeline(steps=[("pre", preprocessor), ("clf", XGBClassifier(n_estimators=200, use_label_encoder=False, eval_metric="logloss", random_state=42))])

#Fit models
print("\nTraining Logistic Regression...")
pipe_log.fit(X_train_full, y_clf_train)

print("\nTraining Random Forest Classifier...")
pipe_rf.fit(X_train_full, y_clf_train)

print("\nTraining XGBClassifier...")
pipe_xgb.fit(X_train_full, y_clf_train)

#Predictions
y_log_pred = pipe_log.predict(X_test_full)
y_log_proba = pipe_log.predict_proba(X_test_full)[:, 1]

y_rf_pred = pipe_rf.predict(X_test_full)
y_rf_proba = pipe_rf.predict_proba(X_test_full)[:, 1]

y_xgb_pred = pipe_xgb.predict(X_test_full)
y_xgb_proba = pipe_xgb.predict_proba(X_test_full)[:, 1]

#Evaluation Helper
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

def eval_class(model_name, y_true, y_pred, y_proba):
    print(f"\n=== {model_name} ===")
    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, zero_division=0))
    print("Recall   :", recall_score(y_true, y_pred, zero_division=0))
    print("F1 Score :", f1_score(y_true, y_pred, zero_division=0))
    try:
        print("ROC AUC  :", roc_auc_score(y_true, y_proba))
    except Exception as e:
        print("ROC AUC  : could not compute -", e)
    print("\nClassification report:\n", classification_report(y_true, y_pred, zero_division=0))

    # confusion matrix plot
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(f"{model_name} Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    save_fig(fig, f"{model_name}_confusion_matrix")

# Evaluate classification models
eval_class("LogisticRegression", y_clf_test, y_log_pred, y_log_proba)
eval_class("RandomForest", y_clf_test, y_rf_pred, y_rf_proba)
eval_class("XGBoost", y_clf_test, y_xgb_pred, y_xgb_proba)

# Save classification pipelines
joblib.dump(pipe_log, MODEL_DIR / "pipe_logistic.pkl")
joblib.dump(pipe_rf, MODEL_DIR / "pipe_random_forest.pkl")
joblib.dump(pipe_xgb, MODEL_DIR / "pipe_xgboost_clf.pkl")
print("\nSaved classification model pipelines in", MODEL_DIR)


#Part B: Regression(Future_Price_5Y)
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

pipe_lin = Pipeline(steps = [("pre", preprocessor), ("reg", LinearRegression())])
pipe_rf_reg = Pipeline(steps = [("pre", preprocessor), ("reg", RandomForestRegressor(n_estimators=80, random_state=42))])
pipe_xgb_reg = Pipeline(steps = [("pre", preprocessor), ("reg", XGBRegressor(n_estimator=200, random_state=42))])

print("\n Training Linear Regressor...")
pipe_lin.fit(X_train_full, y_reg_train)
print("\n Training Random Forest Regressor...")
pipe_rf_reg.fit(X_train_full, y_reg_train)
print("\n Training XGBoost Regressor...")
pipe_xgb_reg.fit(X_train_full, y_reg_train)

# Predictions
y_lin_pred = pipe_lin.predict(X_test_full)
y_rf_reg_pred = pipe_rf_reg.predict(X_test_full)
y_xgb_reg_pred = pipe_xgb_reg.predict(X_test_full)

#Resression Evaluation
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def eval_reg(model_name, y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"\n=== {model_name} ===")
    print("RMSE:", rmse)
    print("MAE :", mae)
    print("R2  :", r2)

    # scatter actual vs predicted
    fig, ax = plt.subplots(figsize=(6,6))
    ax.scatter(y_true, y_pred, alpha=0.3)
    ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--")
    ax.set_xlabel("Actual Future_Price_5Y")
    ax.set_ylabel("Predicted Future_Price_5Y")
    ax.set_title(f"{model_name} - Actual vs Predicted")
    save_fig(fig, f"{model_name}_actual_vs_predicted")

    # Residual histogram
    residuals = y_true - y_pred
    fig2, ax2 = plt.subplots(figsize=(6,4))
    sns.histplot(residuals, kde=True, ax=ax2)
    ax2.set_title(f"{model_name} - Residuals")
    save_fig(fig2, f"{model_name}_residuals")

# Evaluate regression models
eval_reg("LinearRegression", y_reg_test, y_lin_pred)
eval_reg("RandomForestRegressor", y_reg_test, y_rf_reg_pred)
eval_reg("XGBoostRegressor", y_reg_test, y_xgb_reg_pred)

# Save regression pipelines
joblib.dump(pipe_lin, MODEL_DIR / "pipe_linear_regression.pkl")
joblib.dump(pipe_rf_reg, MODEL_DIR / "pipe_random_forest_regressor.pkl")
joblib.dump(pipe_xgb_reg, MODEL_DIR / "pipe_xgboost_reg.pkl")

print("\nSaved regression model pipelines in", MODEL_DIR)

print("\nAll training and evaluation completed. Reports saved to:", REPORT_DIR)