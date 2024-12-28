# score_main.py

import json
import warnings
from collections import defaultdict  # Ensure defaultdict is imported
from fuzzywuzzy import process

warnings.filterwarnings("ignore", message="Using slow pure-python SequenceMatcher.*")

# ---- Chroma and RAG Pipeline ----
import chromadb
from chromadb.config import Settings
from rag_pipeline import query_collection_ollama, embed_text_with_ollama, inventory_collection

# ---- Ollama Embedding ----
from embedding import OllamaEmbeddingFunction

# ---- Initialize Chroma Client for inventory_data ----
client = chromadb.Client(
    Settings(persist_directory="chroma_db_dir")
)
# Assuming inventory_collection is already created in rag_pipeline.py
# If not, ensure it's created here as well
# inventory_collection = client.get_or_create_collection(name="inventory_data")

# ---- Initialize Embedding Function ----
embedding_fn = OllamaEmbeddingFunction(model_name="nomic-embed-text")


def fetch_inventory_items() -> dict:
    """
    Fetches all IDAS items from the inventory_data collection.
    Assumes each document is a JSON with "symptom" and "items" fields.
    Example document:
    {
        "symptom": "General Depression",
        "items": [
            "I feel sad",
            "I have lost interest in activities",
            "I feel hopeless"
        ]
    }
    """
    query = "List all IDAS items."
    inventory_docs = query_collection_ollama(query, "inventory_data", k=100)
    inventory_items = {}
    for doc in inventory_docs:
        try:
            data = json.loads(doc)
            symptom = data.get("symptom")
            items = data.get("items", [])
            if symptom and isinstance(items, list):
                inventory_items[symptom] = items
        except json.JSONDecodeError:
            continue
    return inventory_items


def initialize_scores(inventory_items: dict):
    """
    Initializes scores for 1. Symptoms 2. Items.
    Calculates the maximum possible score of each symptom.
    """
    item_scores = {item: 0 for items in inventory_items.values() for item in items}
    symptom_scores = {symptom: 0 for symptom in inventory_items.keys()}
    max_symptom_scores = {}
    for symptom, items in inventory_items.items():
        max_symptom_scores[symptom] = len(items) * 5
    return item_scores, symptom_scores, max_symptom_scores


def update_scores(item_scores, symptom_scores, ai_response, reverse_keyed_items,
                 item_to_symptoms, max_symptom_scores, match_threshold=80):
    """
    ai_response: list of dicts, e.g.:
    [
      {
        "item":"I feel depressed", 
        "symptom":"General Depression",
        "score":3,
        "explanation":"..."
      }
    ]
    """
    for entry in ai_response:
        if not isinstance(entry, dict):
            continue
        item = entry.get("item")
        symptom = entry.get("symptom")
        score = entry.get("score", 0)

        if not all([item, symptom, score]):
            continue

        # Attempt fuzzy match item
        matched_item, match_score = process.extractOne(item, item_scores.keys())
        if match_score >= match_threshold:
            item = matched_item
        else:
            # If no match but the symptom is known, add the new item dynamically
            if symptom in item_to_symptoms:
                # Add the new item to the inventory
                item_scores[item] = 0
                item_to_symptoms[item].append(symptom)
                max_symptom_scores[symptom] += 5

                # Add to Chroma inventory collection
                doc_id = f"new_item-{item}"
                embedding = embed_text_with_ollama(item)
                inventory_collection.add(
                    documents=[json.dumps({"symptom": symptom, "items": [item]})],
                    metadatas=[{"source": "dynamic_addition"}],
                    ids=[doc_id],
                    embeddings=[embedding]
                )
            else:
                continue

        if symptom not in item_to_symptoms.get(item, []):
            continue

        try:
            score = int(score)
            if 1 <= score <= 5:
                # Reverse-key logic
                if item in reverse_keyed_items:
                    score = 6 - score
                item_scores[item] = score
        except ValueError:
            pass

    # Recompute symptom_scores
    for symptom in symptom_scores:
        associated_items = [
            itm for itm in item_to_symptoms
            if symptom in item_to_symptoms[itm]
        ]
        symptom_scores[symptom] = sum(item_scores.get(itm, 0) for itm in associated_items)

    return item_scores, symptom_scores, max_symptom_scores


def score_conversation(conversation_text, scoring_model_client, inventory_collection):
    """
    Call your 'scoring' model with the full conversation to produce item-symptom scores.
    The model is external, so we do not run anything locally.
    """
    # Fetch current inventory from Chroma
    inventory_items = fetch_inventory_items()

    if not inventory_items:
        return []

    # Initialize scores
    item_scores, symptom_scores, max_symptom_scores = initialize_scores(inventory_items)

    # Map items to symptoms
    item_to_symptoms = defaultdict(list)
    for symptom, items in inventory_items.items():
        for item in items:
            item_to_symptoms[item].append(symptom)

    # Prepare scoring prompt
    gemma_prompt = f'''
You are analyzing a patient's conversation for mental health symptoms.

Instructions:
- If user indicates symptoms, match them to closest IDAS items.
- Assign severity 1-5.
- Always include "explanation" (1-2 sentences) for why that score.
- If no symptom, return [].
- JSON only: [{{"item":"...","symptom":"...","score":int,"explanation":"..."}}] or []

IDAS:
{json.dumps(inventory_items, indent=4)}

Conversation:
{conversation_text}

JSON only.
'''

    messages = [{"role": "user", "content": gemma_prompt}]
    for _attempt in range(3):
        try:
            response = scoring_model_client.chat.completions.create(
                model="google/gemma-2-9b-it",  
                messages=messages,
                temperature=0.3,
                top_p=0.9,
                max_tokens=512,
                stream=False
            )
            complete_content = response.choices[0].message.content.strip()

            # Attempt to parse JSON
            json_output = json.loads(complete_content)
            if not isinstance(json_output, list):
                return []
            valid_ai_scores = []
            for entry in json_output:
                if (isinstance(entry, dict) and
                    "item" in entry and
                    "symptom" in entry and
                    "score" in entry and
                    "explanation" in entry and
                    entry["symptom"] in inventory_items and
                    isinstance(entry["score"], int) and
                    1 <= entry["score"] <= 5):
                    valid_ai_scores.append(entry)
            return valid_ai_scores
        except Exception as e:
            print(f"[ERROR] Attempt {_attempt + 1} failed: {e}")
            continue
    return []
