"""
Load saved classifier and evaluate on a CSV test file (columns: task,label)
"""

import argparse
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def predict(model, tokenizer, texts, batch_size=32):
    all_preds = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer(batch, truncation=True, padding=True, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**{k: v.to(model.device) for k, v in enc.items()})
            logits = outputs.logits.cpu().numpy()
            preds = np.argmax(logits, axis=-1)
            all_preds.extend(preds.tolist())
    return all_preds

if __name__ == "__main__":
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="models/classifier")
    parser.add_argument("--test_csv", type=str, default="data/tasks_test.csv")
    args = parser.parse_args()

    ds = load_dataset("csv", data_files={"test": args.test_csv})["test"]
    texts = ds["task"]
    labels = ds["label"]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    preds = predict(model, tokenizer, texts, batch_size=32)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    print(f"Accuracy: {acc:.4f}  Precision: {p:.4f}  Recall: {r:.4f}  F1: {f1:.4f}")
