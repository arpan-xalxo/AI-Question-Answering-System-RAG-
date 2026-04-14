# vectorstore/store.py
import os
import pickle
import numpy as np
import faiss
from typing import List, Tuple
from config import config


class FAISSVectorStore:
    """
    Manages a FAISS index for storing and searching chunk embeddings.
    
    Index type: IndexFlatIP (exact inner product / cosine similarity)
    For production at scale: switch to IndexIVFFlat or HNSW for speed.
    """

    def __init__(
        self,
        dimension: int = config.EMBEDDING_DIM,
        index_path: str = config.FAISS_INDEX_PATH,
        metadata_path: str = config.METADATA_PATH,
    ):
        self.dimension = dimension
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.index = faiss.IndexFlatIP(dimension)   # cosine sim via dot product
        self.metadata: List[dict] = []              # parallel list to index

    def add(self, embeddings: np.ndarray, metadata: List[dict]) -> None:
        """
        Add embeddings and their metadata to the store.

        Args:
            embeddings: float32 array of shape (n, dim)
            metadata: list of dicts, one per embedding
        """
        assert embeddings.shape[0] == len(metadata), \
            "Embeddings and metadata must have the same length"
        assert embeddings.dtype == np.float32, \
            "Embeddings must be float32"

        self.index.add(embeddings)
        self.metadata.extend(metadata)

    def search(self, query_embedding: np.ndarray, top_k: int = config.TOP_K) -> List[dict]:
        """
        Find top-K most similar chunks to the query embedding.

        Args:
            query_embedding: float32 array of shape (1, dim)
            top_k: number of results to return

        Returns:
            List of metadata dicts with added 'score' field
        """
        if self.index.ntotal == 0:
            return []

        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:   # FAISS returns -1 for empty slots
                continue
            result = dict(self.metadata[idx])
            result["score"] = float(score)
            results.append(result)

        return results

    def save(self) -> None:
        """Persist index and metadata to disk."""
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"[VectorStore] Saved {self.index.ntotal} vectors → {self.index_path}")

    def load(self) -> None:
        """Load index and metadata from disk."""
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"No index found at {self.index_path}")
        self.index = faiss.read_index(self.index_path)
        with open(self.metadata_path, "rb") as f:
            self.metadata = pickle.load(f)
        print(f"[VectorStore] Loaded {self.index.ntotal} vectors from {self.index_path}")

    @property
    def total_vectors(self) -> int:
        return self.index.ntotal