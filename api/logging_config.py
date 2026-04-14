# api/logging_config.py
import logging
import sys

def setup_logging():
    """
    Configure a clean, informative logger for the RAG application.
    Outputting to stdout for easy container logging / terminal viewing.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    # Silence or reduce noise from chatty third-party libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

# Main application logger
logger = logging.getLogger("rag-app")
