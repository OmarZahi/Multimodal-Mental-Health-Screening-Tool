import os
from typing import List, Dict, Any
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
# Ensure the directory exists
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
    """
    Embeds a single string with Ollama's 'nomic-embed-text' model.
    """
    if not text.strip():
        return []
    emb_fn = OllamaEmbeddingFunction(model_name="nomic-embed-text")
    return emb_fn(text)

###############################################################################
# 3) Generic function: load & store file data in a collection
###############################################################################
def load_embed_store(file_path: str, collection, chunk_size: int = 1000, chunk_overlap: int = 200):
    """
    Loads a .txt or .pdf, splits into chunks, embeds each chunk, stores them in 'collection'.
    """
    if file_path.lower().endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path)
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

    # Persist to disk so changes remain after app restarts
    #client.persist()
    print(f"[INFO] Loaded & stored {stored_count} chunks from '{file_path}' into collection '{collection.name}'.")

###############################################################################
# 4) Initialize RAG data (conversation, inventory, patient)
###############################################################################
def initialize_ollama_rag_data():
    """
    Called once at startup to load data from your text files into Chroma.
    Adjust file paths as needed.
    """
    conversation_path = "data/conversation_data.txt"
    inventory_path = "data/IDAS_items.txt"
    patient_path = "data/patient_data.txt"

    # conversation data
    if os.path.exists(conversation_path):
        load_embed_store(conversation_path, conversation_collection)
    else:
        print(f"[WARN] {conversation_path} not found. Skipping conversation load.")

    # IDAS items data
    if os.path.exists(inventory_path):
        load_embed_store(inventory_path, inventory_collection)
    else:
        print(f"[WARN] {inventory_path} not found. Skipping IDAS items load.")

    # patient data
    if os.path.exists(patient_path):
        load_embed_store(patient_path, patient_collection)
    else:
        print(f"[WARN] {patient_path} not found. Skipping patient load.")

###############################################################################
# 5) Query function
###############################################################################
def query_collection_ollama(query: str, collection_name: str, k: int = 3) -> List[str]:
    """
    Embeds 'query' with Ollama, searches the specified Chroma collection,
    returns top-k docs as a list of strings.
    """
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
# 6) Get existing IDAS items from DB
###############################################################################
def fetch_inventory_items_from_db() -> Dict[str, List[str]]:
    """
    Pull all docs from 'inventory_collection' and parse them.
    Each doc is JSON like: {"symptom":"...","items":["item1","item2",...]}
    Return a dict: { symptom -> list of items }.
    """
    dummy_emb = [0.0]*768
    results = inventory_collection.query(query_embeddings=[dummy_emb], n_results=9999)
    items_dict = {}
    if results and "documents" in results and len(results["documents"]) > 0:
        for doc_list in results["documents"]:
            for doc_str in doc_list:
                try:
                    doc_json = json.loads(doc_str)
                    symptom = doc_json.get("symptom")
                    item_list = doc_json.get("items", [])
                    if symptom and isinstance(item_list, list):
                        if symptom not in items_dict:
                            items_dict[symptom] = []
                        for it in item_list:
                            if it not in items_dict[symptom]:
                                items_dict[symptom].append(it)
                except json.JSONDecodeError:
                    continue
    return items_dict

###############################################################################
# 7) Add new item to DB
###############################################################################
def add_new_item_to_inventory(symptom: str, new_item_text: str):
    """
    Store newly recognized item under 'symptom' in 'inventory_collection'.
    """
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

def get_patient_demographics_text() -> str:
    """
    Query the 'patient_data' collection to get the patient's demographic info.
    Return it as a single text string. If none found, returns empty string.
    """
    # We'll do a simple query. If you have a specific patient_id, you could embed that in the prompt:
    # For now, we just ask for "patient demographics."
    query = "Show me the patient's demographics."
    emb = embed_text_with_ollama(query)
    if not emb:
        return ""
    results = patient_collection.query(query_embeddings=[emb], n_results=1)
    if not results or "documents" not in results or len(results["documents"]) == 0:
        return ""
    # results["documents"] is a list of lists
    docs = results["documents"][0] if len(results["documents"]) > 0 else []
    if not docs:
        return ""
    # If the doc is JSON, we can parse or just return as string
    # Suppose your patient_data.txt is JSON-like: {"patient_id":..., "gender":..., "race":...}
    # We'll just join them if there's more than one chunk
    text = "\n".join(docs)
    return text.strip()
