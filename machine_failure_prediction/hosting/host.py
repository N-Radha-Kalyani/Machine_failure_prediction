import os
from pathlib import Path
from huggingface_hub import HfApi

token = os.environ["HF_TOKEN"]
space_repo_id = "RadhaNK/machine-failure-prediction"
deployment_dir = Path("machine_failure_prediction/deployment")

readme = "---\ntitle: Machine Failure Prediction\nemoji: ⚙️\ncolorFrom: blue\ncolorTo: green\nsdk: docker\napp_port: 8501\n---\n\n# Machine Failure Prediction\n\nStreamlit application for machine failure classification.\n"
(deployment_dir / "README.md").write_text(readme, encoding="utf-8")

api = HfApi(token=token)
api.create_repo(
    repo_id=space_repo_id,
    repo_type="space",
    space_sdk="docker",
    private=False,
    exist_ok=True,
)
api.upload_folder(
    folder_path=str(deployment_dir),
    repo_id=space_repo_id,
    repo_type="space",
)
print(f"Deployment files uploaded to https://huggingface.co/spaces/{space_repo_id}")
