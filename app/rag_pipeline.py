# rag_pipeline.py

import os
from typing import List

# ---- File loaders from langchain_community (pip install langchain_community) ----
try:
    from langchain_community.document_loaders import TextLoader, PyPDFLoader
except ImportError:
    raise ImportError("Please install langchain_community: pip install langchain_community")

from langchain.text_splitter import RecursiveCharacterTextSplitter

# ---- Ollama for embeddings (pip install ollama) ----
from embedding import OllamaEmbeddingFunction

# ---- ChromaDB (pip install chromadb) ----
import chromadb
from chromadb.config import Settings

###############################################################################
# 1. Initialize or connect to Chroma
###############################################################################
if not os.path.exists("chroma_db_dir"):
    os.makedirs("chroma_db_dir")

client = chromadb.Client(
    Settings(persist_directory="chroma_db_dir")
)

###############################################################################
# 2. Create separate collections
###############################################################################
conversation_collection = client.get_or_create_collection(name="conversation_data")
inventory_collection = client.get_or_create_collection(name="inventory_data")
patient_collection = client.get_or_create_collection(name="patient_data")

###############################################################################
# 3. Ollama embedding helper function
###############################################################################
def embed_text_with_ollama(text: str) -> List[float]:
    """
    Uses Ollama with the 'nomic-embed-text' model to embed a single piece of text.
    Returns a list of floats (the embedding vector).
    """
    # text must be a string
    if not text.strip():
        return []
    embedding_fn = OllamaEmbeddingFunction(model_name="nomic-embed-text")
    embeddings = embedding_fn([text])  # Pass as a list
    return embeddings[0] if embeddings else []

###############################################################################
# 4. Generic function to load, chunk, embed, store in a collection
###############################################################################
def load_embed_store(
    file_path: str,
    collection,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
):
    """
    Loads a file (text or PDF), splits into chunks, embeds each chunk with Ollama,
    and adds to the given Chroma collection.
    """
    # Choose loader based on file extension
    if file_path.lower().endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        # fallback to TextLoader
        loader = TextLoader(file_path)

    # Load docs
    docs = loader.load()

    # Split
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(docs)

    # Embed & store each chunk
    for i, chunk in enumerate(chunks):
        content = chunk.page_content.strip()
        if not content:
            continue
        embedding = embed_text_with_ollama(content)
        if not embedding:
            continue  # Skip if embedding failed or empty

        doc_id = f"{os.path.basename(file_path)}-{i}"

        # Add to Chroma
        collection.add(
            documents=[content],
            metadatas=[{"source": file_path}],
            ids=[doc_id],
            embeddings=[embedding]
        )

    print(f"[INFO] Loaded & stored {len(chunks)} chunks from '{file_path}' into collection '{collection.name}'.")

###############################################################################
# 5. Initialize all data (conversation, inventory, patient) in their own collections
###############################################################################
def initialize_ollama_rag_data():
    """
    Call this once at startup (or whenever the data changes)
    to load & embed three data files into separate Chroma collections.
    Adjust the file paths as needed.
    """
    conversation_path = "data/conversation_data.txt"
    inventory_path = "data/IDAS.txt"      # or "data/IDAS.pdf"
    patient_path = "data/patient_data.txt"

    # 1) Conversation data
    if os.path.exists(conversation_path):
        load_embed_store(conversation_path, conversation_collection)
    else:
        print(f"[WARN] {conversation_path} not found. Skipping...")

    # 2) Inventory data
    if os.path.exists(inventory_path):
        load_embed_store(inventory_path, inventory_collection)
    else:
        print(f"[WARN] {inventory_path} not found. Skipping...")

    # 3) Patient data
    if os.path.exists(patient_path):
        load_embed_store(patient_path, patient_collection)
    else:
        print(f"[WARN] {patient_path} not found. Skipping...")

###############################################################################
# 6. Query function (using Ollama for the user query embedding)
###############################################################################
def query_collection_ollama(query: str, collection_name: str, k: int = 3) -> List[str]:
    """
    Embeds 'query' with Ollama, searches the specified Chroma collection,
    and returns the top-k documents as a list of strings.
    """
    # pick the collection
    if collection_name == "conversation_data":
        col = conversation_collection
    elif collection_name == "inventory_data":
        col = inventory_collection
    elif collection_name == "patient_data":
        col = patient_collection
    else:
        raise ValueError(f"Unknown collection: {collection_name}")

    # Embed the query
    embedding_fn = OllamaEmbeddingFunction(model_name="nomic-embed-text")
    embeddings = embedding_fn([query])  # Pass as a list
    query_vector = embeddings[0] if embeddings else []

    if not query_vector:
        return []

    # Query Chroma
    results = col.query(
        query_embeddings=[query_vector],
        n_results=k
    )

    if results and "documents" in results and len(results["documents"]) > 0:
        docs = results["documents"][0]
        return docs  # List[str]
    return []
