import os
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

repo_id = os.environ["HF_DATASET_REPO_ID"]
token = os.environ["HF_TOKEN"]
filename = "machine-failure-prediction.csv"

local_csv = hf_hub_download(
    repo_id=repo_id,
    filename=filename,
    repo_type="dataset",
    token=token,
)
df = pd.read_csv(local_csv)

if "Failure" not in df.columns:
    raise ValueError("Expected target column 'Failure' was not found.")

# UDI is an identifier, not a predictive feature.
df = df.drop(columns=["UDI"], errors="ignore")
df = df.dropna(subset=["Failure"])

X = df.drop(columns=["Failure"])
y = df["Failure"]

if y.nunique() < 2:
    raise ValueError("The target column must contain at least two classes.")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=20,
    stratify=y,
)

output_dir = Path("machine_failure_prediction/processed")
output_dir.mkdir(parents=True, exist_ok=True)

X_train.to_csv(output_dir / "x_train.csv", index=False)
X_test.to_csv(output_dir / "x_test.csv", index=False)
y_train.to_frame(name="Failure").to_csv(output_dir / "y_train.csv", index=False)
y_test.to_frame(name="Failure").to_csv(output_dir / "y_test.csv", index=False)

print(f"Rows: {len(df)} | Train: {len(X_train)} | Test: {len(X_test)}")
print("Target distribution:")
print(y.value_counts(normalize=True))
print(f"Processed files saved to {output_dir}")
