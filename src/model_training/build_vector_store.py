import argparse
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss

def build_vector_store(data_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # CSV must have a "text" column
    df = pd.read_csv(data_path)

    if "text" not in df.columns:
        raise ValueError("CSV must contain a 'text' column")

    texts = df["text"].fillna("").tolist()

    # Embed
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = model.encode(texts, convert_to_numpy=True)

    embeddings = embeddings.astype("float32")
    dim = embeddings.shape[1]

    # FAISS index (L2)
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    # Save index
    index_path = os.path.join(output_dir, "vector_store.index")
    faiss.write_index(index, index_path)

    # Save metadata as a simple list
    meta_path = os.path.join(output_dir, "vector_meta.npy")
    np.save(meta_path, np.array(texts, dtype=object))

    print("Vector store built successfully!")
    print("Saved:", index_path)
    print("Saved:", meta_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    build_vector_store(args.data_path, args.output_dir)
