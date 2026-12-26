# FastAPI demonstration with a deterministic regression model
# Install: pip install fastapi uvicorn
# Run: uvicorn lab:app
from fastapi import FastAPI
from pydantic import BaseModel, Field
app=FastAPI()
class Input(BaseModel):
    distance_km: float=Field(ge=0,le=10000)
@app.get("/health")
def health(): return {"status":"ok"}
@app.post("/predict")
def predict(data:Input):
    return {"estimated_minutes": 10+2*data.distance_km,"model":"illustrative baseline"}
if __name__=="__main__":
    assert predict(Input(distance_km=5))["estimated_minutes"]==20
