# config.py
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # LLM
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    LLM_MODEL: str = "gpt-3.5-turbo"
    MAX_TOKENS: int = 512

    # Embeddings
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384

    # Chunking
    CHUNK_SIZE: int = 500        # characters per chunk
    CHUNK_OVERLAP: int = 50      # overlap between chunks

    # Retrieval
    TOP_K: int = 5               # number of chunks to retrieve

    # Storage
    FAISS_INDEX_PATH: str = "vectorstore/faiss.index"
    METADATA_PATH: str = "vectorstore/metadata.pkl"
    UPLOAD_DIR: str = "uploads/"

config = Config()