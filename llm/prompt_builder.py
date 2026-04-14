# llm/prompt_builder.py
from typing import List


SYSTEM_PROMPT = """You are a precise and helpful document assistant.
Your job is to answer questions based ONLY on the provided context excerpts.

Rules:
- Answer only using information from the context below.
- If the context does not contain the answer, say: "I don't have enough information in the provided documents to answer this."
- Do NOT make up facts or use prior knowledge beyond the context.
- Be concise. Cite the source filename when possible.
"""


class PromptBuilder:
    """Builds structured prompts for the LLM from retrieved chunks."""

    def build(self, query: str, retrieved_chunks: List[dict]) -> List[dict]:
        """
        Build a chat-style message list for the LLM.

        Args:
            query: The user's original question.
            retrieved_chunks: List of dicts with 'text' and 'source' keys.

        Returns:
            List of message dicts in OpenAI chat format.
        """
        context = self._format_context(retrieved_chunks)

        user_message = f"""Context:
{context}

Question: {query}

Answer:"""

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ]

    def _format_context(self, chunks: List[dict]) -> str:
        """Format retrieved chunks into a numbered context block."""
        if not chunks:
            return "No context available."

        parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get("source", "unknown")
            text   = chunk.get("text", "")
            score  = chunk.get("score", 0.0)
            parts.append(f"[{i}] (source: {source}, relevance: {score:.2f})\n{text}")

        return "\n\n".join(parts)