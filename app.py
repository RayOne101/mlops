from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import httpx
import os
from model_pipeline import load_model, predict

MODEL_PATH = "model.joblib"
PREFECT_API_URL = os.environ.get("PREFECT_API_URL", "http://127.0.0.1:4200/api")

app = FastAPI()
model = load_model(MODEL_PATH)


class PredictionInput(BaseModel):
    CreditScore: int
    Geography: str
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.post("/predict")
def make_prediction(data: PredictionInput):
    try:
        pred = predict(model, data.model_dump())
        value = float(pred) if isinstance(pred, float) else int(pred)
        return {"prediction": value}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/webhook")
async def github_webhook(request: Request):
    payload = await request.json()
    ref = payload.get("ref", "")
    if ref.endswith("/main"):
        async with httpx.AsyncClient(timeout=10.0) as client:
            deployments = await client.post(
                f"{PREFECT_API_URL}/deployments/filter",
                json={"deployments": {"name": {"any_": ["ml-pipeline-code"]}}},
            )
            items = deployments.json()
            if items:
                deployment_id = items[0]["id"]
                await client.post(
                    f"{PREFECT_API_URL}/deployments/{deployment_id}/create_flow_run",
                    json={"parameters": {}},
                )
    return {"status": "ok"}
