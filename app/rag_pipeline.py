import os
from typing import List
import chromadb
from chromadb.config import Settings
from embedding import OllamaEmbeddingFunction

# Create persistent DB dir if not exist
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

def load_embed_store(file_path: str, collection, chunk_size: int = 1000, chunk_overlap: int = 200):
    from langchain_community.document_loaders import TextLoader, PyPDFLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter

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

    print(f"[INFO] Loaded & stored {stored_count} chunks from '{file_path}' into '{collection.name}'.")

def embed_text_with_ollama(text: str) -> List[float]:
    if not text.strip():
        return []
    emb_fn = OllamaEmbeddingFunction(model_name="nomic-embed-text")
    return emb_fn(text)

def initialize_ollama_rag_data():
    """
    Loads the data from your local files into the Chroma collections.
    """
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

def get_patient_demographics_text() -> str:
    """
    Combine all docs from 'patient_data' collection into a single string.
    """
    dummy_emb = [0.0]*768
    results = patient_collection.query(query_embeddings=[dummy_emb], n_results=9999)
    if not results or "documents" not in results or not results["documents"]:
        return ""
    docs = []
    for doc_list in results["documents"]:
        docs.extend(doc_list)
    return "\n".join(docs).strip()
