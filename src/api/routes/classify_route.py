# src/api/routes/classify_route.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from src.inference.classify import classify_task

router = APIRouter()

class TaskIn(BaseModel):
    task: str

@router.post("/", tags=["classify"])
def classify_endpoint(payload: TaskIn):
    if not payload.task or payload.task.strip() == "":
        raise HTTPException(status_code=400, detail="task must be a non-empty string")
    result = classify_task(payload.task)
    return {"status": "ok", "result": result}
