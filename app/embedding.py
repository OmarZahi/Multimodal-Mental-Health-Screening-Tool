# embedding.py

import ollama
from typing import List


class OllamaEmbeddingFunction:
    """
    A simple embedding function that uses Ollama locally with the 'nomic-embed-text' model.
    """

    def __init__(self, model_name: str = "nomic-embed-text"):
        """
        :param model_name: The Ollama model name for embeddings (default: 'nomic-embed-text').
        """
        self.model_name = model_name

    def __call__(self, input: List[str]) -> List[List[float]]:
        """
        Embeds a list of strings using Ollama.

        :param input: List of strings to embed.
        :return: List of embedding vectors.
        """
        if not input:
            return []

        embeddings = []
        for text in input:
            if not text.strip():
                embeddings.append([])  # or append a zero-vector if preferred
                continue
            response = ollama.embeddings(
                model=self.model_name,
                prompt=text
            )
            embeddings.append(response.get("embedding", []))
        return embeddings
