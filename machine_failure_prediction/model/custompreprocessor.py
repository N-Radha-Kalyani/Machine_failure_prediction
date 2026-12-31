from sklearn.base import BaseEstimator, TransformerMixin
from huggingface_hub import HfApi
import os

repo_id = "RadhaNK/machine-failure-prediction-data"
token = os.getenv("HF_TOKEN")
api = HfApi(token=token)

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
    
api.upload_file(
    path_or_fileobj="machine_failure_prediction/model/custompreprocessor.py",
    path_in_repo="custompreprocessor.py",  
    repo_id=repo_id,
    repo_type="dataset",
)
