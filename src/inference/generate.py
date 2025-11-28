from .load_models import load_generator, DEVICE
import torch
import html
import re

_tok, _gen = None, None

def _ensure_loaded():
    global _tok, _gen
    if _gen is None:
        _tok, _gen = load_generator("distilgpt2")

def clean_text(t: str) -> str:
    t = html.unescape(t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def optimize_task(task: str) -> str:
    """
    Natural, deterministic task optimizer.
    Produces short, clean, human-like actionable instructions.
    Zero hallucination.
    """

    t = task.strip()
    t = " ".join(t.split())  # normalize whitespace
    lower = t.lower()

    # Words to strip
    remove_words = [
        "please", "kindly", "just", "basically", "actually",
        "literally", "somehow", "maybe", "try to"
    ]
    for w in remove_words:
        lower = lower.replace(w, "")

    lower = lower.strip()

    # Action verbs that should remain at the start
    action_verbs = [
        "go", "do", "run", "walk", "exercise", "practice", 
        "cook", "clean", "buy", "shop", "call", "read", 
        "write", "review", "study", "organize", "fix",
        "start", "finish", "complete", "prepare"
    ]

    first = lower.split()[0]

    # If the first word is already a natural verb → keep it
    if first in action_verbs:
        cleaned = lower.capitalize()
    else:
        # Otherwise, make it a complete instruction
        cleaned = "Complete " + lower

    # Fix double verbs (e.g., "Complete finish X")
    for v in ["finish", "study", "review", "write", "prepare", "create", "analyze"]:
        wrong = f"Complete {v} "
        if cleaned.lower().startswith(wrong.lower()):
            cleaned = cleaned[len("Complete "):].capitalize()

    # Limit to 12 words
    words = cleaned.split()
    if len(words) > 12:
        cleaned = " ".join(words[:12])

    cleaned = cleaned.replace("  ", " ").strip()

    return cleaned
