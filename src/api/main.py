# src/api/main.py
from fastapi import FastAPI
from src.api.routes.classify_route import router as classify_router
from src.api.routes.optimize_route import router as optimize_router
from src.api.routes.recommend_route import router as recommend_router

app = FastAPI(title="AI Task Assistant", version="0.1")

app.include_router(classify_router, prefix="/classify")
app.include_router(optimize_router, prefix="/optimize")
app.include_router(recommend_router, prefix="/recommend")

@app.get("/")
def home():
    return {"status": "AI Task Assistant API Running"}
