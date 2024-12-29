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

from embedding import OllamaEmbeddingFunction

###############################################################################
# 1) Chroma DB folder
###############################################################################
if not os.path.exists("chroma_db_dir"):
    os.makedirs("chroma_db_dir")

client = chromadb.Client(
    Settings(persist_directory="chroma_db_dir")
)

embedding_fn = OllamaEmbeddingFunction(model_name="nomic-embed-text")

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

def embed_text_with_ollama(text: str) -> List[float]:
    return embedding_fn(text)

def load_embed_store(file_path: str, collection, chunk_size=1000, chunk_overlap=200):
    if file_path.lower().endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path)

    docs = loader.load()
    if not docs:
        print(f"[INFO] No text found in '{file_path}'. Skipping chunking.")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)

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
            embeddings=[embedding]
        )
        stored_count += 1

    print(f"[INFO] Loaded & stored {stored_count} chunks from '{file_path}' into collection '{collection.name}'.")

def initialize_ollama_rag_data():
    convo_path = "data/conversation_data.txt"
    inv_path   = "data/IDAS.txt"
    pat_path   = "data/patient_data.txt"

    if os.path.exists(convo_path):
        load_embed_store(convo_path, conversation_collection)
    else:
        print(f"[WARN] {convo_path} not found. Skipping...")

    if os.path.exists(inv_path):
        load_embed_store(inv_path, inventory_collection)
    else:
        print(f"[WARN] {inv_path} not found. Skipping...")

    if os.path.exists(pat_path):
        load_embed_store(pat_path, patient_collection)
    else:
        print(f"[WARN] {pat_path} not found. Skipping...")

def query_collection_ollama(query: str, collection_name: str, k: int = 3) -> List[str]:
    if collection_name == "conversation_data":
        col = conversation_collection
    elif collection_name == "inventory_data":
        col = inventory_collection
    elif collection_name == "patient_data":
        col = patient_collection
    else:
        raise ValueError(f"Unknown collection: {collection_name}")

    vector = embed_text_with_ollama(query)
    if not vector:
        return []

    results = col.query(query_embeddings=[vector], n_results=k)
    if results and "documents" in results and len(results["documents"])>0:
        return results["documents"][0]
    return []
