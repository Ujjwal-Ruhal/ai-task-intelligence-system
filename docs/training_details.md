# Training Details — AI Task Assistant

## Environment
- python 3.10+
- torch (1.13+), transformers, datasets, sentence-transformers, faiss-cpu

## Classifier
- Model: distilbert-base-uncased
- Tokenizer: AutoTokenizer from transformers
- Labels: 5 classes (work, study, health, shopping, other)
- Training recipe:
  - epochs: 3
  - optimizer: AdamW (handled by Trainer)
  - batch size: 16
  - learning_rate: 5e-5
  - weight_decay: 0.01
  - evaluation_strategy: epoch
- Metrics: accuracy, precision, recall, weighted F1

## Vector store
- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Index: FAISS IndexFlatIP (cosine similarity with normalized vectors)
- Stored: `vector_store.index` and `vector_meta.npy`

## Reproducibility
- Seed: 42 (set in training script `--seed`)
- Save model and tokenizer to `models/classifier/`
- To reproduce results, install requirements and run:
  - `python src/model_training/classifier_train.py --data_path data/tasks.csv`
  - `python src/model_training/build_vector_store.py --data_path data/productivity_tips.csv`

## Hardware
- CPU-only is possible but training will be slow. Use GPU (CUDA) for practical runtimes.

## Notes
- For Kaggle submission, include `models/` directory or training notebook that can recreate model weights.
- Avoid proprietary datasets or closed-source models to comply with winner license obligations.
