# src/inference/load_models.py
import os
import numpy as np
import faiss
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_classifier(model_dir="models/classifier"):
    # classifier saved by Phase2
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(DEVICE)
    model.eval()
    # read label map
    label2name = {}
    map_path = os.path.join(model_dir, "label2name.txt")
    if os.path.exists(map_path):
        with open(map_path, "r", encoding="utf-8") as f:
            for line in f:
                k, v = line.strip().split("\t")
                label2name[int(k)] = v
    return tokenizer, model, label2name

def load_generator(gen_model_name="distilgpt2"):
    # generator for optimization
    tok = AutoTokenizer.from_pretrained(gen_model_name)
    model = AutoModelForCausalLM.from_pretrained(gen_model_name)
    model.to(DEVICE)
    model.eval()
    return tok, model

def load_vector_store():
    import os
    import numpy as np
    import faiss
    from sentence_transformers import SentenceTransformer

    index_path = "models/vector_store/vector_store.index"
    meta_path = "models/vector_store/vector_meta.npy"

    # File check
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(f"Vector store files not found in {os.path.dirname(index_path)}")

    # Load FAISS
    index = faiss.read_index(index_path)

    # Load metadata (handles dict OR list)
    raw = np.load(meta_path, allow_pickle=True)

    # Case 1: metadata is a dict
    if isinstance(raw, np.ndarray) and raw.shape == () and isinstance(raw.item(), dict):
        d = raw.item()
        meta = [d[k] for k in sorted(d.keys())]

    # Case 2: metadata is a list (YOUR CASE)
    elif isinstance(raw, np.ndarray):
        meta = raw.tolist()

    else:
        raise ValueError("Unsupported metadata format in vector_meta.npy")

    # Embedder load
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    return index, meta, embedder

