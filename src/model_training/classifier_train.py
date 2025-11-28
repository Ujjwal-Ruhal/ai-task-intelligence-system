"""
Train a DistilBERT text classifier.
Expected dataset (CSV): data/tasks.csv with columns: "task", "label"
Labels must be integers (0 .. N-1) and you should provide a label2name mapping below.
Saves final model to models/classifier/
"""

import os
import random
import argparse
from datasets import load_dataset, ClassLabel, DatasetDict
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# -------------------------
# Utilities
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -------------------------
# Metrics
# -------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    return {"accuracy": acc, "precision": p, "recall": r, "f1": f1}


# -------------------------
# Main
# -------------------------
def main(args):
    set_seed(args.seed)

    # label mapping — update as per your dataset
    # Example: 0: work, 1: study, 2: health, 3: shopping, 4: misc
    label2name = {0: "work", 1: "study", 2: "health", 3: "shopping", 4: "other"}
    num_labels = len(label2name)

    # Load dataset from CSV (expects columns "task" and "label")
    dataset = load_dataset("csv", data_files={"train_file": args.data_path})

    # simple train/val split
    split = dataset["train_file"].train_test_split(test_size=args.test_size, seed=args.seed)
    ds = DatasetDict({"train": split["train"], "validation": split["test"]})


    model_checkpoint = args.model_checkpoint
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_checkpoint, num_labels=num_labels)

    def preprocess(batch):
        return tokenizer(batch["task"], truncation=True, max_length=args.max_length)

    ds = ds.map(preprocess, batched=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        logging_steps=50,
        seed=args.seed,
        save_total_limit=2,     # safe
    )


    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    # Save model, tokenizer, and label map
    os.makedirs(args.output_dir, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    # write label2name
    with open(os.path.join(args.output_dir, "label2name.txt"), "w", encoding="utf-8") as f:
        for k, v in label2name.items():
            f.write(f"{k}\t{v}\n")

    print("Training complete. Model saved to", args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/tasks.csv", help="CSV file path")
    parser.add_argument("--model_checkpoint", type=str, default="distilbert-base-uncased")
    parser.add_argument("--output_dir", type=str, default="models/classifier")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
