from fastapi import FastAPI

from afsi.models.schemas import (
    URLPredictRequest,
    URLPredictResponse,
    APPPredictRequest,
    APPPredictResponse,
    UserSusceptibilityRequest,
    UserSusceptibilityResponse,
)
from afsi.pipeline.url_pipeline import predict_url
from afsi.pipeline.app_pipeline import predict_app
from afsi.pipeline.user_pipeline import predict_user_susceptibility
from afsi.storage.blacklist_store import get_blacklist

app = FastAPI(title="anti-fraud-susceptible-identification", version="2.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/url/predict", response_model=URLPredictResponse)
def url_predict(req: URLPredictRequest):
    return predict_url(req)


@app.post("/app/predict", response_model=APPPredictResponse)
def app_predict(req: APPPredictRequest):
    return predict_app(req)


@app.post("/user/susceptibility/predict", response_model=UserSusceptibilityResponse)
def user_predict(req: UserSusceptibilityRequest):
    return predict_user_susceptibility(req)


@app.get("/blacklist/url")
def url_blacklist():
    return {"records": get_blacklist("url")}


@app.get("/blacklist/app")
def app_blacklist():
    return {"records": get_blacklist("app")}
