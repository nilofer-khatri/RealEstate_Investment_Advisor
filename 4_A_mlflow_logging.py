# src/3_modeling_with_mlflow.py
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, mean_squared_error, mean_absolute_error, r2_score)

# ------------------------
# Paths & config
# ------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_IN = ROOT / "Data" / "cleaned_india_housing_prices.csv"
REPORT_DIR = ROOT / "Reports" / "Model_Reports"
MODEL_DIR = ROOT / "models"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

EXPERIMENT_NAME = "realestate_experiment"

# Optional: set tracking URI if using remote server
# mlflow.set_tracking_uri("http://127.0.0.1:5000")  # uncomment if you run a remote MLflow server

# Create/get experiment
mlflow.set_experiment(EXPERIMENT_NAME)

# ------------------------
# Load data
# ------------------------
df = pd.read_csv(DATA_IN)
# drop identifiers if present
if "ID" in df.columns:
    df = df.drop(columns=["ID"])

# features and targets
X = df.drop(columns=["Good_Investment", "Future_Price_5Y"])
y_clf = df["Good_Investment"]
y_reg = df["Future_Price_5Y"]

# simple split
X_train, X_test, y_clf_train, y_clf_test, y_reg_train, y_reg_test = train_test_split(
    X, y_clf, y_reg, test_size=0.2, random_state=42
)

# ------------------------
# Preprocessor
# ------------------------
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# newer sklearn uses sparse_output parameter
from sklearn import __version__ as sklearn_version
if tuple(map(int, sklearn_version.split(".")[:2])) >= (1, 4):
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
else:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("onehot", ohe)
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, cat_cols)
], remainder="drop")

# ------------------------
# Helper functions for plots and metrics
# ------------------------
def save_confusion_matrix(y_true, y_pred, filename):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    out = REPORT_DIR / filename
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out

def eval_classification(y_true, y_pred, y_proba):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        roc = roc_auc_score(y_true, y_proba)
    except Exception:
        roc = None
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "roc_auc": roc}

def eval_regression(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"rmse": rmse, "mae": mae, "r2": r2}

# ------------------------
# MODELS TO TRAIN (examples)
# ------------------------
models_clf = {
    "logistic_regression": Pipeline([("pre", preprocessor), ("clf", LogisticRegression(max_iter=1000))]),
    "random_forest": Pipeline([("pre", preprocessor), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))])
}
# optional XGBoost if installed
try:
    from xgboost import XGBClassifier
    models_clf["xgboost"] = Pipeline([("pre", preprocessor), ("clf", XGBClassifier(n_estimators=200, use_label_encoder=False, eval_metric="logloss", random_state=42))])
    xgboost_available = True
except Exception:
    xgboost_available = False

models_reg = {
    "linear_regression": Pipeline([("pre", preprocessor), ("reg", LinearRegression())]),
    "rf_regressor": Pipeline([("pre", preprocessor), ("reg", RandomForestRegressor(n_estimators=80, max_depth=12, min_samples_split=5, n_jobs=-1, random_state=42))])
}
try:
    from xgboost import XGBRegressor
    models_reg["xgboost_reg"] = Pipeline([("pre", preprocessor), ("reg", XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42))])
except Exception:
    pass

# ------------------------
# Train & log classification models (with MLflow)
# ------------------------
for name, pipeline in models_clf.items():
    with mlflow.start_run(run_name=f"clf_{name}"):
        mlflow.log_param("model_name", name)
        mlflow.log_param("numeric_cols", len(numeric_cols))
        mlflow.log_param("categorical_cols", len(cat_cols))
        # Train
        pipeline.fit(X_train, y_clf_train)
        # Predict
        y_pred = pipeline.predict(X_test)
        # proba if available
        y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline.named_steps[pipeline.steps[-1][0]], "predict_proba") or hasattr(pipeline, "predict_proba") else None

        # Evaluate
        metrics = eval_classification(y_clf_test, y_pred, y_proba)
        for k, v in metrics.items():
            if v is not None:
                mlflow.log_metric(k, float(v))

        # Confusion matrix artifact
        cm_path = save_confusion_matrix(y_clf_test, y_pred, f"{name}_confusion.png")
        mlflow.log_artifact(str(cm_path), artifact_path="plots")

        # Log the sklearn pipeline (saves preprocessor + estimator)
        try:
            mlflow.sklearn.log_model(pipeline, artifact_path="model")
        except Exception as e:
            # fallback: save with joblib and log as artifact
            local_path = MODEL_DIR / f"{name}_fallback.joblib"
            joblib.dump(pipeline, local_path)
            mlflow.log_artifact(str(local_path), artifact_path="model_fallback")

        print(f"Logged classification run: {name}. metrics: {metrics}")

# ------------------------
# Train & log regression models
# ------------------------
for name, pipeline in models_reg.items():
    with mlflow.start_run(run_name=f"reg_{name}"):
        mlflow.log_param("model_name", name)
        mlflow.log_param("numeric_cols", len(numeric_cols))
        mlflow.log_param("categorical_cols", len(cat_cols))

        pipeline.fit(X_train, y_reg_train)
        y_pred = pipeline.predict(X_test)

        metrics = eval_regression(y_reg_test, y_pred)
        for k, v in metrics.items():
            mlflow.log_metric(k, float(v))

        # Actual vs predicted plot
        fig, ax = plt.subplots(figsize=(6,5))
        ax.scatter(y_reg_test, y_pred, alpha=0.3)
        ax.plot([y_reg_test.min(), y_reg_test.max()], [y_reg_test.min(), y_reg_test.max()], 'r--')
        ax.set_xlabel("Actual Future_Price_5Y")
        ax.set_ylabel("Predicted Future_Price_5Y")
        fig_path = REPORT_DIR / f"{name}_actual_vs_pred.png"
        fig.savefig(fig_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        mlflow.log_artifact(str(fig_path), artifact_path="plots")

        # Log model
        try:
            mlflow.sklearn.log_model(pipeline, artifact_path="model")
        except Exception:
            local_path = MODEL_DIR / f"{name}_fallback.joblib"
            joblib.dump(pipeline, local_path)
            mlflow.log_artifact(str(local_path), artifact_path="model_fallback")

        print(f"Logged regression run: {name}. metrics: {metrics}")

print("All models trained and logged to MLflow under experiment:", EXPERIMENT_NAME)
