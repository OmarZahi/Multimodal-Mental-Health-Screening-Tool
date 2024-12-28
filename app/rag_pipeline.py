# rag_pipeline.py

import os
from typing import List

try:
    from langchain_community.document_loaders import TextLoader, PyPDFLoader
except ImportError:
    raise ImportError("Please install langchain_community: pip install langchain_community")

from langchain.text_splitter import RecursiveCharacterTextSplitter

import chromadb
from chromadb.config import Settings

# Import the new embedding function (single string -> single vector)
from embedding import OllamaEmbeddingFunction

###############################################################################
# 1. Ensure local folder structure for Chroma
###############################################################################
if not os.path.exists("chroma_db_dir"):
    os.makedirs("chroma_db_dir")

###############################################################################
# 2. Create a Chroma client
###############################################################################
client = chromadb.Client(
    Settings(persist_directory="chroma_db_dir")
)

###############################################################################
# 3. Create one global embedding function instance
###############################################################################
embedding_fn = OllamaEmbeddingFunction(model_name="nomic-embed-text")

###############################################################################
# 4. Create separate collections with the correct embedding function
#    per the new Chroma 0.4.16+ signature.
###############################################################################
conversation_collection = client.get_or_create_collection(
    name="conversation_data",
    embedding_function=embedding_fn
)

inventory_collection = client.get_or_create_collection(
    name="inventory_data",
    embedding_function=embedding_fn
)

patient_collection = client.get_or_create_collection(
    name="patient_data",
    embedding_function=embedding_fn
)

###############################################################################
# 5. Helper to embed text with Ollama (a single string -> single vector)
###############################################################################
def embed_text_with_ollama(text: str) -> List[float]:
    """
    Reuse the same OllamaEmbeddingFunction instance.
    """
    return embedding_fn(text)

###############################################################################
# 6. Generic function to load, split, embed, store in a collection
###############################################################################
def load_embed_store(file_path: str, collection, chunk_size: int = 1000, chunk_overlap: int = 200):
    """
    Loads a file (text or PDF), splits into chunks, 
    embeds each chunk as a single vector, and stores them in Chroma.
    """
    if file_path.lower().endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path)

    docs = loader.load()
    if not docs:
        print(f"[INFO] No text found in '{file_path}'. Skipping chunking.")
        return

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = text_splitter.split_documents(docs)

    stored_count = 0
    for i, chunk in enumerate(chunks):
        content = chunk.page_content.strip()
        if not content:
            continue

        embedding = embed_text_with_ollama(content)
        if not embedding:
            continue

        doc_id = f"{os.path.basename(file_path)}-{i}"
        collection.add(
            documents=[content],
            metadatas=[{"source": file_path}],
            ids=[doc_id],
            embeddings=[embedding]  # must be a list of embeddings
        )
        stored_count += 1

    print(f"[INFO] Loaded & stored {stored_count} chunks from '{file_path}' into collection '{collection.name}'.")

###############################################################################
# 7. Initialize all data at startup
###############################################################################
def initialize_ollama_rag_data():
    """
    Loads/embeds/stores three data files into their respective Chroma collections.
    Adjust the file paths as needed.
    """
    conversation_path = "data/conversation_data.txt"
    inventory_path = "data/IDAS.txt"
    patient_path = "data/patient_data.txt"

    # conversation_data
    if os.path.exists(conversation_path):
        load_embed_store(conversation_path, conversation_collection)
    else:
        print(f"[WARN] {conversation_path} not found. Skipping...")

    # inventory_data
    if os.path.exists(inventory_path):
        load_embed_store(inventory_path, inventory_collection)
    else:
        print(f"[WARN] {inventory_path} not found. Skipping...")

    # patient_data
    if os.path.exists(patient_path):
        load_embed_store(patient_path, patient_collection)
    else:
        print(f"[WARN] {patient_path} not found. Skipping...")

###############################################################################
# 8. Query function (using Ollama embeddings)
###############################################################################
def query_collection_ollama(query: str, collection_name: str, k: int = 3) -> List[str]:
    """
    Embeds 'query' as a single vector with Ollama, searches the specified collection,
    returns top-k documents as a list of strings.
    """
    if collection_name == "conversation_data":
        col = conversation_collection
    elif collection_name == "inventory_data":
        col = inventory_collection
    elif collection_name == "patient_data":
        col = patient_collection
    else:
        raise ValueError(f"Unknown collection: {collection_name}")

    query_vector = embed_text_with_ollama(query)
    if not query_vector:
        return []

    results = col.query(query_embeddings=[query_vector], n_results=k)
    if results and "documents" in results and len(results["documents"]) > 0:
        return results["documents"][0]  # list of doc strings
    return []
