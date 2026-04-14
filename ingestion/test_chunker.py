# ingestion/test_chunker.py
from ingestion.chunker import TextChunker

if __name__ == "__main__":
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)

    sample_text = "A" * 250  # 250 chars of 'A'
    chunks = chunker.split(sample_text)

    print(f"Input length : {len(sample_text)}")
    print(f"Number of chunks: {len(chunks)}")
    for i, c in enumerate(chunks):
        print(f"  Chunk {i}: len={len(c)}, starts_with='{c[:10]}'")

    print("\n--- With Metadata ---")
    meta_chunks = chunker.split_with_metadata("Hello world. " * 20, source="test.pdf")
    for m in meta_chunks[:3]:
        print(m)