# src/api/routes/recommend_route.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from src.inference.recommend import recommend_tips

router = APIRouter()

class TaskIn(BaseModel):
    task: str
    top_k: int = 5

@router.post("/", tags=["recommend"])
def recommend_endpoint(payload: TaskIn):
    if not payload.task or payload.task.strip() == "":
        raise HTTPException(status_code=400, detail="task must be a non-empty string")
    tips = recommend_tips(payload.task, top_k=payload.top_k)
    return {"status": "ok", "recommendations": tips}
