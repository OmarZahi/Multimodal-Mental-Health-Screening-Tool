import ollama
from typing import List

class OllamaEmbeddingFunction:
    """
    A simple embedding function that uses Ollama locally with
    the 'nomic-embed-text' model (or whichever you prefer).
    
    NOTE for Chroma >= 0.4.16:
    The signature must be: __call__(self, input: str) -> List[float].
    """

    def __init__(self, model_name: str = "nomic-embed-text"):
        self.model_name = model_name

    def __call__(self, input: str) -> List[float]:
        """
        Embeds the string `input` using Ollama and returns the embedding vector.
        CHROMA requires the parameter name EXACTLY as "input" in the signature.
        """
        if not input.strip():
            return []
        response = ollama.embeddings(
            model=self.model_name,
            prompt=input
        )
        return response.get("embedding", [])
