# embeddings/embedder.py
import numpy as np
from typing import List
from sentence_transformers import SentenceTransformer
from config import config
from api.logging_config import logger


class Embedder:
    """
    Wraps SentenceTransformer to generate embeddings for text chunks.
    
    Model: all-MiniLM-L6-v2 (384-dim, fast, strong quality for RAG)
    """

    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = config.EMBEDDING_DIM

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed a list of text strings.

        Args:
            texts: List of text chunks to embed.

        Returns:
            np.ndarray of shape (len(texts), embedding_dim), dtype float32
        """
        if not texts:
            return np.array([], dtype=np.float32)

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,   # ← Important for cosine similarity via dot product
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single user query.

        Returns:
            np.ndarray of shape (1, embedding_dim)
        """
        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embedding.astype(np.float32)