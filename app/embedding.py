import ollama
from typing import List

class OllamaEmbeddingFunction:
    

    def __init__(self, model_name: str = "nomic-embed-text"):
        self.model_name = model_name

    def __call__(self, input: str) -> List[float]:
        
        if not input.strip():
            return []
        response = ollama.embeddings(
            model=self.model_name,
            prompt=input
        )
        return response.get("embedding", [])