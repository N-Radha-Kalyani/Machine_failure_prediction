import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from huggingface_hub import HfApi
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)
x_test = "hf://datasets/RadhaNK/machine-failure-prediction-data/x_test.csv"
x_train = "hf://datasets/RadhaNK/machine-failure-prediction-data/x_train.csv"
y_test = "hf://datasets/RadhaNK/machine-failure-prediction-data/y_test.csv"
y_train = "hf://datasets/RadhaNK/machine-failure-prediction-data/y_train.csv"

X_train = pd.read_csv(x_train)
X_test = pd.read_csv(x_test)
y_train = pd.read_csv(y_train)
y_test = pd.read_csv(y_test)


class FixOutlierRotationalSpeed(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        column="Rotational speed",
        capped_column="Rotational_speed_capped",
    ):
        self.column = column
        self.capped_column = capped_column

    def fit(self, X, y=None):
        q1 = X[self.column].quantile(0.25)
        q3 = X[self.column].quantile(0.75)
        iqr = q3 - q1
        self.lower_bound_ = q1 - 1.5 * iqr
        self.upper_bound_ = q3 + 1.5 * iqr
        return self

    def transform(self, X):
        X = X.copy()
        X[self.capped_column] = X[self.column].clip(
            lower=self.lower_bound_,
            upper=self.upper_bound_,
        )
        return X.drop(columns=[self.column])

categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
numerical_cols = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
if "Rotational speed" in categorical_cols:
    categorical_cols.remove("Rotational speed")
if "Rotational speed" in numerical_cols:
    numerical_cols.remove("Rotational speed")
numerical_cols.append("Rotational_speed_capped")

preprocessor = ColumnTransformer(transformers=[("encoder", OneHotEncoder(), categorical_cols),( "scaler",StandardScaler(),numerical_cols)])

pipeline = Pipeline([
    ("iqr_capping", FixOutlierRotationalSpeed()),
    ("preprocessor", preprocessor),
    ("decisiontreeclassifier", DecisionTreeClassifier(random_state=20)),
])

param_grid = {
    "decisiontreeclassifier__max_depth": [3, 5, 7, 12, 15],
    "decisiontreeclassifier__min_samples_leaf": [5, 10, 12, 15],
    "decisiontreeclassifier__min_samples_split": [8, 10, 12, 15],
    "decisiontreeclassifier__class_weight": [None, "balanced"],
}

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("Machine-Failure-Prediction")
mlflow.sklearn.autolog(max_tuning_runs=None, log_models=False)

search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="recall",
    cv=5,
    n_jobs=-1,
)

with mlflow.start_run(run_name="decision-tree-grid-search"):
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    predictions = best_model.predict(X_test)

    metrics = {
        "test_accuracy": accuracy_score(y_test, predictions),
        "test_precision": precision_score(y_test, predictions, zero_division=0),
        "test_recall": recall_score(y_test, predictions, zero_division=0),
        "test_f1": f1_score(y_test, predictions, zero_division=0),
        "best_cv_recall": search.best_score_,
    }

    mlflow.log_params(search.best_params_)
    mlflow.log_param("model_type", "DecisionTreeClassifier")
    mlflow.log_metrics(metrics)

print("Best parameters:", search.best_params_)
print("Test metrics:", metrics)
print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
print(classification_report(y_test, predictions, zero_division=0))

model_dir = Path("machine_failure_prediction/model")
model_dir.mkdir(parents=True, exist_ok=True)
model_path = model_dir / "best_model_machine_failure_prediction.joblib"
joblib.dump(best_model, model_path)

token=os.getenv("HF_TOKEN")
model_repo_id = "RadhaNK/machine-failure-prediction-model"
api = HfApi(token=token)
api.create_repo(repo_id=model_repo_id, repo_type="model", private=False, exist_ok=True)
api.upload_file(
    path_or_fileobj=str(model_path),
    path_in_repo=model_path.name,
    repo_id=model_repo_id,
    repo_type="model",
)
print(f"Saved and uploaded model to {model_repo_id}/{model_path.name}")
