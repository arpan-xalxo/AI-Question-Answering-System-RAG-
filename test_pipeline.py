# test_pipeline.py
"""
End-to-end RAG pipeline test.
Uses only the prompt builder (no real PDF or OpenAI call needed to verify wiring).
"""
from ingestion.chunker import TextChunker
from embeddings.embedder import Embedder
from vectorstore.store import FAISSVectorStore
from llm.prompt_builder import PromptBuilder
from config import config

if __name__ == "__main__":
    print("=== RAG Pipeline Wiring Test ===\n")

    # Simulate what ingest() does
    sample_text = """
    Artificial Intelligence (AI) is transforming industries worldwide.
    Machine learning, a subset of AI, enables computers to learn from data.
    Deep learning uses neural networks with many layers to solve complex problems.
    Natural language processing (NLP) allows machines to understand human language.
    Large language models like GPT are trained on vast amounts of text data.
    """ * 5  # repeat to get enough content for multiple chunks

    chunker  = TextChunker()
    embedder = Embedder()
    store    = FAISSVectorStore(
        index_path="vectorstore/test_pipeline.index",
        metadata_path="vectorstore/test_pipeline.pkl",
    )
    builder  = PromptBuilder()

    # Chunk + embed + store
    chunks = chunker.split_with_metadata(sample_text.strip(), source="ai_intro.txt")
    texts  = [c["text"] for c in chunks]
    embeddings = embedder.embed_texts(texts)
    store.add(embeddings, chunks)

    print(f"Chunks created : {len(chunks)}")
    print(f"Vectors stored : {store.total_vectors}")

    # Simulate query pipeline (without LLM call)
    query   = "What is deep learning?"
    q_vec   = embedder.embed_query(query)
    results = store.search(q_vec, top_k=3)

    print(f"\nQuery: '{query}'")
    print("Retrieved chunks:")
    for r in results:
        print(f"  [score={r['score']:.4f}] {r['text'][:80]}...")

    # Build prompt and inspect
    messages = builder.build(query, results)
    print(f"\nPrompt built with {len(messages)} messages ✅")
    print(f"Context preview:\n{messages[1]['content'][:300]}...")

    print("\n✅ Full pipeline wired correctly (excluding LLM API call)")