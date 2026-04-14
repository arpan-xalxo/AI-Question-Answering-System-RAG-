# embeddings/test_embedder.py
import numpy as np
from embeddings.embedder import Embedder

if __name__ == "__main__":
    embedder = Embedder()

    texts = [
        "The capital of France is Paris.",
        "Python is a programming language.",
        "Paris is the largest city in France.",
    ]

    embeddings = embedder.embed_texts(texts)
    print(f"Embeddings shape : {embeddings.shape}")
    print(f"Embedding dtype  : {embeddings.dtype}")
    print(f"First vector norm: {np.linalg.norm(embeddings[0]):.4f}")  # Should be ~1.0

    # Similarity test: chunks 0 and 2 should be more similar than 0 and 1
    sim_0_2 = np.dot(embeddings[0], embeddings[2])
    sim_0_1 = np.dot(embeddings[0], embeddings[1])
    print(f"\nSimilarity (France-France): {sim_0_2:.4f}")
    print(f"Similarity (France-Python): {sim_0_1:.4f}")
    print(f"Semantic sanity check passed: {sim_0_2 > sim_0_1}")

    # Query test
    query_vec = embedder.embed_query("What is the capital of France?")
    print(f"\nQuery embedding shape: {query_vec.shape}")