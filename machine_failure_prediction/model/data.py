import os
from pathlib import Path
from huggingface_hub import HfApi

token = os.environ["HF_TOKEN"]
repo_id = "RadhaNK/machine-failure-prediction-data"
data_file = Path("machine_failure_prediction/data/machine-failure-prediction.csv")

if not data_file.is_file():
    raise FileNotFoundError(
        f"Dataset not found: {data_file}. Place the CSV at this path before running."
    )

api = HfApi(token=token)
api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
api.upload_file(
    path_or_fileobj=str(data_file),
    path_in_repo=data_file.name,
    repo_id=repo_id,
    repo_type="dataset",
)
print(f"Uploaded {data_file.name} to {repo_id}")
