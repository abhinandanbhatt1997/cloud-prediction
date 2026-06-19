import io
import json
import numpy as np
import torch
import mlflow.pytorch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
from datetime import datetime

app = FastAPI(title="Cloud Forecasting Prediction Endpoint")
mlflow.set_tracking_uri("http://127.0.0.1:5000")

Model  = None

@app.on_event("startup")
def load_latest_champion_model():


    global MODEL
    print(f"Fetching the champion model variant from MLFlow Registry")
    try:
        model_uri ="models:/CloudForecastingChampion/1"
        MODEL = mlflow.pytorch.load_model(model_uri)
        MODEL.eval()
        print("Champion model loaded into memory. Ready for requests!")
    except Exception as e:
        print("Failed to load model: {e}")
        raise RuntimeError("Model registry unreachable or empty.")


class InferencePayload(BaseModel):
    temperature_c: float
    humidity_percent: float
    pressure_lag_3h: float
    satellite_matrix_flattened: list[float]

@app.post("/predict")
def predict_cloud_density(payload: InferencePayload):
    if MODEL is None:
        raise HTTPException(status_code=503,detail="Model not initialzed")
    try:
        tab_tensor = torch.tensor(
            [[payload.temperature_c, payload.humidity_percent, payload.pressure_lag_3h]], dtype-float32
        )
        img_tensor = torch.tensor([payload.satellite_matrix_flattened], dtype=float32)

        with torch.no_grad():
            prediction = MODEL(tab_tensor, img_tensor)
            predicted_value = float(prediction.item())

        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "inputs": payload.dict(exclude={"satellite_matrix_flattened"}),
            "prediction": predicted_value
        }
        with open("data/inference_data_capture.jsonl", "a") as log_file:
            log_file.write(json.dumps(log_entry) + "\n")
        return {
            "status":"success",
            "predicted_cloud_density": round(predicted_value, 4)
        }
    except Exception as r:
        raise HTTPException(status_code=500, detail = f"Inference Failure: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host = "0.0.0.0", port=8000)
