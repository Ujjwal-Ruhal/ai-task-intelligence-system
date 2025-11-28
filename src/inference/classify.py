# src/inference/classify.py
from .load_models import load_classifier, DEVICE
import torch
from typing import Tuple

# lazy load
_tokenizer, _model, _label2name = None, None, None

def _ensure_loaded():
    global _tokenizer, _model, _label2name
    if _model is None:
        _tokenizer, _model, _label2name = load_classifier()

def classify_task(task: str) -> dict:
    """
    Returns: {label_id: int, label: str, scores: list of logits/probs}
    """
    _ensure_loaded()
    enc = _tokenizer([task], truncation=True, padding=True, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = _model(**enc)
        logits = out.logits.cpu().numpy()[0]
        probs = torch.softmax(torch.tensor(logits), dim=0).numpy().tolist()
        pred = int(logits.argmax())
    label = _label2name.get(pred, str(pred))
    return {"label_id": pred, "label": label, "probs": probs}
