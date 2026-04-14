# ingestion/parser.py
import os
from pypdf import PdfReader
from config import config


class PDFParser:
    """Extracts raw text from PDF files."""

    def __init__(self, upload_dir: str = config.UPLOAD_DIR):
        self.upload_dir = upload_dir
        os.makedirs(upload_dir, exist_ok=True)

    def extract_text(self, file_path: str) -> str:
        """
        Extract all text from a PDF file.

        Args:
            file_path: Absolute or relative path to the PDF file.

        Returns:
            A single string of all extracted text.

        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If no text could be extracted.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        reader = PdfReader(file_path)
        pages_text = []

        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                pages_text.append(text.strip())

        if not pages_text:
            raise ValueError(f"No extractable text found in: {file_path}")

        full_text = "\n\n".join(pages_text)
        return full_text

    def get_metadata(self, file_path: str) -> dict:
        """Extract basic metadata from a PDF."""
        reader = PdfReader(file_path)
        info = reader.metadata or {}
        return {
            "filename": os.path.basename(file_path),
            "num_pages": len(reader.pages),
            "author": info.get("/Author", "Unknown"),
            "title": info.get("/Title", "Unknown"),
        }
