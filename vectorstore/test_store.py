# vectorstore/test_store.py
import numpy as np
from embeddings.embedder import Embedder
from vectorstore.store import FAISSVectorStore

if __name__ == "__main__":
    embedder = Embedder()
    store = FAISSVectorStore()

    # Sample chunks
    chunks = [
        {"chunk_id": 0, "text": "Python is a popular programming language.", "source": "doc1.pdf"},
        {"chunk_id": 1, "text": "The Eiffel Tower is located in Paris, France.", "source": "doc1.pdf"},
        {"chunk_id": 2, "text": "Machine learning uses algorithms to learn from data.", "source": "doc2.pdf"},
        {"chunk_id": 3, "text": "Paris is the capital and largest city of France.", "source": "doc2.pdf"},
    ]

    texts = [c["text"] for c in chunks]
    embeddings = embedder.embed_texts(texts)

    store.add(embeddings, chunks)
    print(f"Total vectors in index: {store.total_vectors}")

    # Search
    query = "What is the capital city of France?"
    query_vec = embedder.embed_query(query)
    results = store.search(query_vec, top_k=2)

    print(f"\nQuery: '{query}'")
    print("Top results:")
    for r in results:
        print(f"  [score={r['score']:.4f}] {r['text']}")

    # Save & reload
    store.save()
    store2 = FAISSVectorStore()
    store2.load()
    results2 = store2.search(query_vec, top_k=2)
    print(f"\nAfter reload — top result: {results2[0]['text']}")