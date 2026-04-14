# llm/test_prompt.py
from llm.prompt_builder import PromptBuilder

if __name__ == "__main__":
    builder = PromptBuilder()

    chunks = [
        {"text": "Paris is the capital of France.", "source": "geo.pdf", "score": 0.91},
        {"text": "The Eiffel Tower stands 330 meters tall.", "source": "geo.pdf", "score": 0.72},
    ]

    messages = builder.build("What is the capital of France?", chunks)

    for msg in messages:
        print(f"[{msg['role'].upper()}]\n{msg['content']}\n{'─'*60}")