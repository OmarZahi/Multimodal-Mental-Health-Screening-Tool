import os
from typing import List, Dict
import json

# Document loaders for text/PDF
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Chroma
import chromadb
from chromadb.config import Settings

# Our Ollama embedding
from embedding import OllamaEmbeddingFunction

###############################################################################
# 1) Initialize or connect to Chroma (persist across runs)
###############################################################################
if not os.path.exists("chroma_db_dir"):
    os.makedirs("chroma_db_dir")

client = chromadb.Client(
    Settings(persist_directory="chroma_db_dir")
)

conversation_collection = client.get_or_create_collection(
    name="conversation_data",
    embedding_function=OllamaEmbeddingFunction(model_name="nomic-embed-text")
)
inventory_collection = client.get_or_create_collection(
    name="inventory_data",
    embedding_function=OllamaEmbeddingFunction(model_name="nomic-embed-text")
)
patient_collection = client.get_or_create_collection(
    name="patient_data",
    embedding_function=OllamaEmbeddingFunction(model_name="nomic-embed-text")
)

###############################################################################
# 2) Embedding helper
###############################################################################
def embed_text_with_ollama(text: str) -> List[float]:
    if not text.strip():
        return []
    emb_fn = OllamaEmbeddingFunction(model_name="nomic-embed-text")
    return emb_fn(text)

###############################################################################
# 3) load_embed_store
###############################################################################
def load_embed_store(file_path: str, collection, chunk_size: int = 1000, chunk_overlap: int = 200):
    if file_path.lower().endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path, encoding='utf-8')
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(docs)

    stored_count = 0
    for i, chunk in enumerate(chunks):
        content = chunk.page_content.strip()
        if not content:
            continue
        emb = embed_text_with_ollama(content)
        if not emb:
            continue
        doc_id = f"{os.path.basename(file_path)}-{i}"
        collection.add(
            documents=[content],
            metadatas=[{"source": file_path}],
            ids=[doc_id],
            embeddings=[emb]
        )
        stored_count += 1

    # client.persist()
    print(f"[INFO] Loaded & stored {stored_count} chunks from '{file_path}' into collection '{collection.name}'.")

###############################################################################
# 4) initialize_ollama_rag_data
###############################################################################
def initialize_ollama_rag_data():
    conversation_path = "data/conversation_data.txt"
    inventory_path = "data/IDAS_items.txt"
    patient_path = "data/patient_data.txt"

    if os.path.exists(conversation_path):
        load_embed_store(conversation_path, conversation_collection)
    else:
        print(f"[WARN] {conversation_path} not found. Skipping conversation load.")

    if os.path.exists(inventory_path):
        load_embed_store(inventory_path, inventory_collection)
    else:
        print(f"[WARN] {inventory_path} not found. Skipping IDAS items load.")

    if os.path.exists(patient_path):
        load_embed_store(patient_path, patient_collection)
    else:
        print(f"[WARN] {patient_path} not found. Skipping patient load.")

###############################################################################
# 5) query_collection_ollama
###############################################################################
def query_collection_ollama(query: str, collection_name: str, k: int = 3) -> List[str]:
    if collection_name == "conversation_data":
        col = conversation_collection
    elif collection_name == "inventory_data":
        col = inventory_collection
    elif collection_name == "patient_data":
        col = patient_collection
    else:
        raise ValueError(f"Unknown collection: {collection_name}")

    emb = embed_text_with_ollama(query)
    if not emb:
        return []
    results = col.query(query_embeddings=[emb], n_results=k)
    if results and "documents" in results and len(results["documents"]) > 0:
        return results["documents"][0]
    return []

###############################################################################
# 6) add_new_item_to_inventory
###############################################################################
def add_new_item_to_inventory(symptom: str, new_item_text: str):
    if not new_item_text.strip():
        return
    doc_json = {
        "symptom": symptom,
        "items": [new_item_text.strip()]
    }
    doc_str = json.dumps(doc_json)
    emb = embed_text_with_ollama(doc_str)
    doc_id = f"new_item_{symptom}_{new_item_text[:25].replace(' ', '_')}"
    inventory_collection.add(
        documents=[doc_str],
        metadatas=[{"source": "dynamic_addition"}],
        ids=[doc_id],
        embeddings=[emb]
    )
    # client.persist()
    print(f"[INFO] Added new item under '{symptom}': {new_item_text}")

###############################################################################
# 7) get_patient_demographics_text
###############################################################################
def get_patient_demographics_text() -> str:
    """
    Retrieve all doc chunks from 'patient_data' and combine them.
    """
    dummy_emb = [0.0]*768
    results = patient_collection.query(query_embeddings=[dummy_emb], n_results=9999)
    if not results or "documents" not in results or not results["documents"]:
        return ""
    docs = []
    for doc_list in results["documents"]:
        docs.extend(doc_list)
    return "\n".join(docs).strip()