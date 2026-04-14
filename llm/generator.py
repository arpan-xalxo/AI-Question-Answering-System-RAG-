# llm/generator.py
from openai import OpenAI
from typing import List
from config import config


class LLMGenerator:
    """Calls OpenAI API to generate answers from a prompt."""

    def __init__(self):
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        self.model  = config.LLM_MODEL

    def generate(self, messages: List[dict]) -> str:
        """
        Generate a response from the LLM.

        Args:
            messages: Chat-format message list from PromptBuilder.

        Returns:
            The LLM's answer as a string.
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=config.MAX_TOKENS,
            temperature=0.2,   # Low temp = factual, deterministic answers
        )
        return response.choices[0].message.content.strip()