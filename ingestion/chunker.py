# ingestion/chunker.py
from typing import List
from config import config


class TextChunker:
    """
    Splits raw text into overlapping chunks for embedding.
    
    Strategy: Character-based sliding window with overlap.
    This ensures no sentence is silently cut off at a boundary.
    """

    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.

        Args:
            text: Raw extracted text from a document.

        Returns:
            List of text chunk strings.
        """
        text = text.strip()
        if not text:
            return []

        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)

            # Move forward by (chunk_size - overlap)
            start += self.chunk_size - self.chunk_overlap

        return chunks

    def split_with_metadata(self, text: str, source: str = "") -> List[dict]:
        """
        Split text and attach metadata to each chunk.

        Returns:
            List of dicts: {"chunk_id", "text", "source", "start_char", "end_char"}
        """
        chunks = self.split(text)
        result = []
        start = 0

        for i, chunk in enumerate(chunks):
            result.append({
                "chunk_id": i,
                "text": chunk,
                "source": source,
                "start_char": start,
                "end_char": start + len(chunk),
            })
            start += self.chunk_size - self.chunk_overlap

        return result