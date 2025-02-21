import ollama

class OllamaEmbeddingFunction:
    def __init__(self, model_name="nomic-embed-text"):
        self.model_name = model_name

    def __call__(self, input: str):
        """
        Return the embeddings from Ollama.
        """
        response = ollama.embeddings(prompt=input, model=self.model_name)
        # Uncomment the following line to debug the response if needed:
        # print("Ollama response:", response)
        if "data" in response and response["data"]:
            return response["data"][0]["embedding"]
        elif "embedding" in response:
            return response["embedding"]
        else:
            raise ValueError(f"Unexpected response format from Ollama: {response}")
