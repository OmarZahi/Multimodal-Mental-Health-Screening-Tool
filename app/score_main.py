# score_main.py

import json
import warnings
from collections import defaultdict
from fuzzywuzzy import process

warnings.filterwarnings("ignore", message="Using slow pure-python SequenceMatcher.*")

from rag_pipeline import (
    query_collection_ollama,
    embed_text_with_ollama,
    inventory_collection
)

def fetch_inventory_items() -> dict:
    query = "List all IDAS items."
    docs = query_collection_ollama(query, "inventory_data", k=100)
    inv_items = {}
    for d in docs:
        try:
            data = json.loads(d)
            s = data.get("symptom")
            items = data.get("items", [])
            if s and isinstance(items, list):
                if s not in inv_items:
                    inv_items[s] = []
                for it in items:
                    if it not in inv_items[s]:
                        inv_items[s].append(it)
        except:
            continue
    return inv_items

def initialize_scores(inventory_items: dict):
    # 0 for each known item & symptom
    item_scores = {i:0 for arr in inventory_items.values() for i in arr}
    symptom_scores = {s:0 for s in inventory_items}
    return item_scores, symptom_scores

def update_scores(item_scores, symptom_scores, ai_response,
                  reverse_keyed_items, item_to_symptoms, match_threshold=80):
    for entry in ai_response:
        if not isinstance(entry, dict):
            continue
        raw_item = entry.get("item","").strip()
        raw_sym  = entry.get("symptom","").strip()
        raw_scr  = entry.get("score", 0)
        if not raw_item or not raw_sym:
            continue

        # fuzzy match
        if item_scores:
            best_match, fuzz_val = process.extractOne(raw_item, item_scores.keys())
        else:
            best_match, fuzz_val = (None,0)

        if best_match and fuzz_val>=match_threshold:
            final_item = best_match
        else:
            # new item => add
            final_item = raw_item
            item_scores[final_item] = 0
            if final_item not in item_to_symptoms:
                item_to_symptoms[final_item] = []
            if raw_sym not in item_to_symptoms[final_item]:
                item_to_symptoms[final_item].append(raw_sym)

            # store in IDAS & Chroma
            new_doc = {"symptom":raw_sym,"items":[final_item]}
            doc_id = f"new_item-{final_item}"
            emb = embed_text_with_ollama(final_item)
            inventory_collection.add(
                documents=[json.dumps(new_doc)],
                metadatas=[{"source":"dynamic_addition"}],
                ids=[doc_id],
                embeddings=[emb]
            )
            # append to IDAS.txt
            try:
                with open("data/IDAS.txt","a",encoding="utf-8") as f:
                    f.write(json.dumps(new_doc)+"\n")
            except Exception as e:
                print("[WARN] Could not append new item to IDAS.txt:", e)

        # check reverse
        if final_item in reverse_keyed_items:
            if 1<= raw_scr <=5:
                raw_scr = 6 - raw_scr
            else:
                continue
        else:
            if not (1<=raw_scr<=5):
                continue

        item_scores[final_item] = raw_scr

        # ensure item->sym
        if final_item not in item_to_symptoms:
            item_to_symptoms[final_item] = []
        if raw_sym not in item_to_symptoms[final_item]:
            item_to_symptoms[final_item].append(raw_sym)

    # recalc
    for s in symptom_scores:
        total=0
        for it in item_to_symptoms:
            if s in item_to_symptoms[it]:
                total+= item_scores.get(it,0)
        symptom_scores[s] = total

    return item_scores, symptom_scores

def score_conversation(full_text:str, scoring_model_client, inventory_collection) -> list:
    """
    Nemo sees entire conversation in a psychological clinic setting.
    It must identify any mentioned symptom, match or create an item, assign 1..5, give short explanation.
    """
    inv_map = fetch_inventory_items()
    if not inv_map:
        return []

    system_prompt = f"""
You are a psychological clinic screening model. 
Your job: 
1) Identify ANY symptom references in the conversation below (e.g. "I feel depressed"). 
2) Match them to IDAS items or create new if none found. 
3) Provide a severity 1..5. 
4) ALWAYS give "explanation" in 1 short sentence. 
5) If no symptoms => return []. 
6) JSON ONLY: [{{"item":"...","symptom":"...","score":int,"explanation":"..."}}]
No disclaimers or internal text.

IDAS:
{json.dumps(inv_map, indent=2)}

Conversation:
{full_text}

JSON only.
"""
    messages = [{"role":"user","content":system_prompt}]
    try:
        resp = scoring_model_client.chat.completions.create(
            model="nvidia/llama-3.1-nemotron-70b-instruct",
            messages=messages,
            temperature=0.4,
            top_p=0.9,
            max_tokens=512,
            stream=False
        )
        raw = resp.choices[0].message.content.strip()
        if not raw:
            print("[score_conversation] Nemo returned empty. => []")
            return []
        print("[score_conversation] RAW Nemo content =>", raw)

        data = json.loads(raw)
        if not isinstance(data, list):
            return []
        results=[]
        for e in data:
            if (isinstance(e, dict)
               and "item" in e
               and "symptom" in e
               and "score" in e
               and "explanation" in e
               and isinstance(e["score"], int)
               and 1<= e["score"]<=5):
                results.append(e)
        return results
    except Exception as ex:
        print("[ERROR] Nemo scoring:", ex)
        return []
