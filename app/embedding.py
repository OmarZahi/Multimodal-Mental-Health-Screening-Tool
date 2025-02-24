import ollama

class OllamaEmbeddingFunction:
    def __init__(self, model_name="nomic-embed-text"):
        self.model_name = model_name

    def __call__(self, input: str):
        response = ollama.embeddings(prompt=input, model=self.model_name)
        if "data" in response and response["data"]:
            return response["data"][0]["embedding"]
        elif "embedding" in response:
            return response["embedding"]
        else:
            raise ValueError(f"Unexpected response format from Ollama: {response}")
