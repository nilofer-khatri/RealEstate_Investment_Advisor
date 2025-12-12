# src/mlflow_register_and_promote.py
from mlflow.tracking import MlflowClient
import mlflow
from pathlib import Path
import time
from mlflow.exceptions import MlflowException

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_NAME = "realestate_experiment"
MODEL_NAME = "RealEstate_RF_Classifier"   # choose a stable model name you want in registry
TARGET_METRIC = "roc_auc"                 # metric used to pick best classifier run (or 'rmse' for regression)

# set tracking URI if needed (uncomment)
# mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()

# get experiment id
experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
if experiment is None:
    raise RuntimeError(f"Experiment {EXPERIMENT_NAME} not found")
exp_id = experiment.experiment_id

# search runs and find best by metric
runs = client.search_runs(experiment_ids=[exp_id], filter_string="", run_view_type=1, max_results=1000)
# filter only runs that logged our metric
good_runs = [r for r in runs if TARGET_METRIC in r.data.metrics]
if not good_runs:
    raise RuntimeError(f"No runs with metric {TARGET_METRIC} found")

# choose best run: highest metric (for rmse you'd pick lowest)
best_run = max(good_runs, key=lambda r: r.data.metrics.get(TARGET_METRIC))
best_run_id = best_run.info.run_id
print("Best run id:", best_run_id, "metric:", best_run.data.metrics[TARGET_METRIC])

# Get the model artifact path from the run (assumes it was logged with artifact_path="model")
model_artifact_uri = f"runs:/{best_run_id}/model"
print("Model artifact URI:", model_artifact_uri)

# create or get registered model safely
try:
    registered_model = client.create_registered_model(MODEL_NAME)
    print(f"Registered model '{MODEL_NAME}' already exists.")
except MlflowException as e:
    print(f"Registered model '{MODEL_NAME}' not found — creating a new one.")
    registered_model = client.create_registered_model(MODEL_NAME)

# ---------- create a new model version from the best run ----------
# model_artifact_uri must point to the logged model; we used "runs:/{run_id}/model"
model_version = client.create_model_version(
    name=MODEL_NAME,
    source=model_artifact_uri,
    run_id=best_run_id
)
print("Registered model version:", model_version.version)

# wait a moment then transition to Staging
time.sleep(1)
client.transition_model_version_stage(name=MODEL_NAME, version=model_version.version, stage="Staging")
print(f"Model {MODEL_NAME} version {model_version.version} moved to Staging")
