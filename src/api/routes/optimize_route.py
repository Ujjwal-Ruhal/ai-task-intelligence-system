from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from src.inference.generate import optimize_task

router = APIRouter()

class TaskIn(BaseModel):
    task: str

@router.post("/", tags=["optimize"])
def optimize_endpoint(payload: TaskIn):
    if not payload.task or payload.task.strip() == "":
        raise HTTPException(status_code=400, detail="task must be a non-empty string")

    out = optimize_task(payload.task)
    return {"status": "ok", "optimized_task": out}
