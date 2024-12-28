# score_main.py

import json
import warnings
from collections import defaultdict
from fuzzywuzzy import process

warnings.filterwarnings("ignore", message="Using slow pure-python SequenceMatcher.*")

# ---- Chroma and RAG Pipeline ----
from rag_pipeline import (
    query_collection_ollama,
    embed_text_with_ollama,
    inventory_collection
)

# ---- Ollama Embedding (unused directly here, but for reference) ----
from embedding import OllamaEmbeddingFunction

def fetch_inventory_items() -> dict:
    """
    Fetch all IDAS items from the inventory_data collection by
    querying "List all IDAS items." Each doc is assumed to be JSON with
    "symptom" and "items" fields.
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
    Initializes scores for items and symptoms, plus maximum possible for each symptom.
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
            "item": "I feel depressed", 
            "symptom": "General Depression",
            "score": 3,
            "explanation": "..."
          }
        ]
    """
    for entry in ai_response:
        if not isinstance(entry, dict):
            continue
        item = entry.get("item")
        symptom = entry.get("symptom")
        score = entry.get("score", 0)

        # Basic checks
        if not (item and symptom):
            continue

        # Attempt fuzzy match item
        matched_item, match_score = process.extractOne(item, item_scores.keys())
        if match_score >= match_threshold:
            item = matched_item
        else:
            # If no match but symptom known, add new item
            if symptom in item_to_symptoms:
                item_scores[item] = 0
                item_to_symptoms[item].append(symptom)
                max_symptom_scores[symptom] += 5

                # Also add it to the Chroma inventory
                doc_id = f"new_item-{item}"
                emb = embed_text_with_ollama(item)
                inventory_collection.add(
                    documents=[json.dumps({"symptom": symptom, "items": [item]})],
                    metadatas=[{"source": "dynamic_addition"}],
                    ids=[doc_id],
                    embeddings=[emb]
                )
            else:
                continue

        # Make sure the matched item is actually under that symptom
        if symptom not in item_to_symptoms.get(item, []):
            continue

        # Range check 1-5
        if isinstance(score, int) and 1 <= score <= 5:
            # Reverse-key logic
            if item in reverse_keyed_items:
                score = 6 - score
            item_scores[item] = score

    # Recompute symptom-level sums
    for s in symptom_scores:
        associated_items = [it for it in item_to_symptoms if s in item_to_symptoms[it]]
        symptom_scores[s] = sum(item_scores.get(it, 0) for it in associated_items)

    return item_scores, symptom_scores, max_symptom_scores

def score_conversation(conversation_text, scoring_model_client, inventory_collection):
    """
    Calls the 'scoring' model with the full conversation to produce item-symptom scores.
    
    NOTE: Now Nemo is the scoring model, so we changed to something like
      model="nvidia/nemo-largemodel-3b" (placeholder name).
    """
    inventory_items = fetch_inventory_items()
    if not inventory_items:
        return []

    # Build a prompt for Nemo
    scoring_prompt = f"""
You are analyzing a patient's conversation for mental health symptoms using the Nemo model.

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
"""

    messages = [{"role": "user", "content": scoring_prompt}]
    for attempt in range(3):
        try:
            response = scoring_model_client.chat.completions.create(
                model="nvidia/llama-3.1-nemotron-70b-instruct", 
                messages=messages,
                temperature=0.3,
                top_p=0.9,
                max_tokens=512,
                stream=False
            )
            complete_content = response.choices[0].message.content.strip()
            json_output = json.loads(complete_content)

            # Must be a list of dicts
            if not isinstance(json_output, list):
                return []
            valid_ai_scores = []
            for entry in json_output:
                # minimal validation
                if (isinstance(entry, dict) and
                    "item" in entry and
                    "symptom" in entry and
                    "score" in entry and
                    "explanation" in entry and
                    isinstance(entry["score"], int) and
                    1 <= entry["score"] <= 5):
                    valid_ai_scores.append(entry)

            return valid_ai_scores
        except Exception as e:
            print(f"[ERROR] Nemo attempt {attempt + 1} failed: {e}")
            continue

    return []
