import os
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from sklearn.model_selection import train_test_split

repo_id = "RadhaNK/machine-failure-prediction-data"
token = os.getenv("HF_TOKEN")
api = HfApi(token=token)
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
    random_state=20
)

X_train.to_csv("x_train.csv",index=False)
X_test.to_csv("x_test.csv",index=False)
y_train.to_csv("y_train.csv",index=False)
y_test.to_csv("y_test.csv",index=False)

files = ["x_train.csv","x_test.csv","y_train.csv","y_test.csv"]

for fp in files:
  api.upload_file(
      path_or_fileobj=fp,
      path_in_repo=fp,
      repo_id=repo_id,
      repo_type="dataset"
  )
