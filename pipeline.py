# pipeline.py
import os
from typing import Optional
from config import config
from ingestion.parser import PDFParser
from ingestion.chunker import TextChunker
from embeddings.embedder import Embedder
from vectorstore.store import FAISSVectorStore
from llm.prompt_builder import PromptBuilder
from llm.generator import LLMGenerator
from api.logging_config import logger


class RAGPipeline:
    """
    End-to-end RAG pipeline.

    Ingestion  : PDF → chunks → embeddings → FAISS index
    Query      : question → embedding → top-K chunks → prompt → LLM → answer
    """

    def __init__(self):
        logger.info("Initializing RAG pipeline components...")
        self.parser   = PDFParser()
        self.chunker  = TextChunker()
        self.embedder = Embedder()
        self.store    = FAISSVectorStore()
        self.builder  = PromptBuilder()
        self._generator: LLMGenerator | None = None  # lazy — only init on first query

        # Load existing index if available
        if os.path.exists(config.FAISS_INDEX_PATH):
            self.store.load()
            logger.info(f"Loaded existing index ({self.store.total_vectors} vectors)")
        else:
            logger.warning("No existing index found — ingest a document first.")

    # ── INGESTION ──────────────────────────────────────────────────
    def ingest(self, file_path: str) -> dict:
        """
        Parse a PDF, chunk it, embed chunks, and store in FAISS.

        Returns:
            Summary dict with num_chunks and source filename.
        """
        logger.info(f"Ingesting document: {file_path}")

        # Step 1: Extract text
        text = self.parser.extract_text(file_path)
        meta = self.parser.get_metadata(file_path)
        logger.info(f"Extracted {len(text)} chars from {meta['num_pages']} pages")

        # Step 2: Chunk
        chunks = self.chunker.split_with_metadata(text, source=meta["filename"])
        logger.info(f"Created {len(chunks)} chunks")

        # Step 3: Embed
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.embed_texts(texts)
        logger.debug(f"Generated embeddings: shape={embeddings.shape}")

        # Step 4: Store
        self.store.add(embeddings, chunks)
        self.store.save()
        logger.info(f"Ingestion complete. Total vectors in store: {self.store.total_vectors}")

        return {
            "filename": meta["filename"],
            "num_pages": meta["num_pages"],
            "num_chunks": len(chunks),
            "total_vectors": self.store.total_vectors,
        }

    # ── QUERY ──────────────────────────────────────────────────────
    def query(self, question: str, top_k: Optional[int] = None) -> dict:
        """
        Answer a question using RAG.

        Returns:
            Dict with 'answer', 'sources', and 'retrieved_chunks'.
        """
        if self.store.total_vectors == 0:
            logger.warning("Query attempt on empty index.")
            return {
                "answer": "No documents have been ingested yet.",
                "sources": [],
                "retrieved_chunks": [],
            }

        top_k = top_k or config.TOP_K
        logger.info(f"Processing query: '{question}' (top_k={top_k})")

        # Step 1: Embed query
        query_vec = self.embedder.embed_query(question)

        # Step 2: Retrieve
        chunks = self.store.search(query_vec, top_k=top_k)
        if chunks:
            logger.info(f"Retrieved {len(chunks)} chunks (top score: {chunks[0]['score']:.4f})")
        else:
            logger.info("No relevant chunks found.")

        # Step 3: Build prompt
        messages = self.builder.build(question, chunks)

        # Step 4: Generate answer (lazy-init generator)
        if self._generator is None:
            self._generator = LLMGenerator()
        answer = self._generator.generate(messages)
        logger.info("Answer generated successfully.")

        return {
            "answer": answer,
            "sources": list({c["source"] for c in chunks}),
            "retrieved_chunks": chunks,
        }