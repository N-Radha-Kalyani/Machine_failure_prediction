import os

import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Machine Failure Prediction", page_icon="⚙️")
st.title("Machine Failure Prediction")
st.write("Enter machine operating measurements to estimate the failure class.")

MODEL_REPO_ID = os.environ.get("HF_MODEL_REPO_ID", "YOUR_HF_USERNAME/machine_failure_prediction_model")
MODEL_FILENAME = "best_model_machine_failure_prediction.joblib"

@st.cache_resource
def load_model():
    token = os.getenv("HF_TOKEN")
    path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_FILENAME,
        repo_type="model",
        token=token,
    )
    return joblib.load(path)

try:
    model = load_model()
except Exception as exc:
    st.error("Could not load the model. Check the Space secrets and model repository.")
    st.exception(exc)
    st.stop()

with st.form("prediction_form"):
    machine_type = st.selectbox("Machine type", ["L", "M", "H"])
    air_temperature = st.number_input("Air temperature [K]", value=298.1, step=0.1)
    process_temperature = st.number_input("Process temperature [K]", value=308.6, step=0.1)
    rotational_speed = st.number_input("Rotational speed [rpm]", min_value=0, value=1500, step=10)
    torque = st.number_input("Torque [Nm]", min_value=0.0, value=40.0, step=0.1)
    tool_wear = st.number_input("Tool wear [min]", min_value=0, value=0, step=1)
    submitted = st.form_submit_button("Predict")

if submitted:
    input_data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temperature,
        "Process temperature [K]": process_temperature,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
    }])
    prediction = int(model.predict(input_data)[0])
    st.subheader("Prediction")
    if prediction == 1:
        st.error("Potential machine failure detected.")
    else:
        st.success("No machine failure predicted.")
    st.write(f"Predicted class: {prediction}")
