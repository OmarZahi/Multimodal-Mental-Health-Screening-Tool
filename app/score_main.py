import json
from typing import List, Dict
from openai import OpenAI

from rag_pipeline import (
    fetch_inventory_items_from_db,
    add_new_item_to_inventory,
    embed_text_with_ollama
)

###############################################################################
# 1) Hardcode IDAS dictionary + short descriptions (allowed)
###############################################################################
IDAS_SYMPTOM_DESCRIPTIONS = {
    "General Depression": (
        "Feelings of being down, miserable, and/or hopeless; difficulty recovering "
        "from such moods; pessimism about the future; pervasive shame and/or guilt; "
        "inferior self-worth; suicidal thoughts or behavior."
    ),
    "Dysphoria": (
        "Feeling sad, blue, down, unhappy, miserable, and discouraged. High scorers "
        "are pessimistic about their future, often tearful or crying."
    ),
    "Lassitude": (
        "Sleepy, tired, sluggish, drowsy, and exhausted; feelings of fatigue and "
        "reduced energy; trouble getting out of bed; problems getting going."
    ),
    "Suicidality": (
        "Thoughts about death, as well as more specific thoughts or plans of killing "
        "oneself. Possibly believing the world is better off without them."
    ),
    "Insomnia": (
        "Reduced sleep quantity/quality; trouble falling asleep, frequent awakenings, "
        "early morning awakening, or poor or less sleep than usual."
    ),
    "Appetite Loss": (
        "Reduction or loss of appetite, reduced interest in food, skipping meals, "
        "eating less than usual, often leading to weight loss."
    ),
    "Appetite Gain": (
        "Increased appetite, heightened interest in food, eating when not hungry, "
        "eating more than usual, possibly leading to weight gain."
    ),
    "Ill Temper": (
        "Subjective and behavioral manifestations of anger, irritability, and hostility."
    ),
    "Panic": (
        "Shortness of breath, dizziness, racing or pounding heart, sweating, trembling, "
        "chest pain, numbness/tingling, hot flashes or chills, fear of losing control."
    ),
    "Traumatic Intrusions": (
        "Re-living aspects of a trauma (flashbacks, disturbing memories, triggers, dreams) "
        "leading to distress when reminded."
    ),
    "Traumatic Avoidance": (
        "Avoiding thoughts, feelings, conversations, people, or places that remind "
        "one of a traumatic event."
    ),
    "Claustrophobia": (
        "Fear and avoidance of small, tight, closed spaces (tunnels, elevators, "
        "crowded rooms, etc.)."
    ),
    "Social Anxiety": (
        "Fear/avoidance of social interactions. Feeling shy, timid, uneasy meeting new people, "
        "making eye contact, or talking in public."
    ),
    "Cleaning": (
        "Worry about dirt, germs, contamination; repeated hand-washing or avoiding objects "
        "for fear of contamination."
    ),
    "Ordering": (
        "Repeatedly counting, arranging, or ordering things in a precise way; needing to start "
        "over if interrupted; rituals for everyday tasks."
    ),
    "Checking": (
        "Repeatedly checking lights, appliances, locked doors, or verifying tasks; "
        "nagging doubts about having done something."
    ),
    "Well-Being": (
        "Feelings of contentment, satisfaction, optimism and positivity about life; "
        "managing stress effectively; emotional stability and a balanced perspective."
    ),
    "Mania": (
        "Periods of abnormally elevated mood, energy, and activity; grandiosity, "
        "racing thoughts, impulsive behavior, reduced need for sleep."
    ),
    "Euphoria": (
        "A state of intense happiness or elation; boundless energy and optimism; "
        "feeling 'on top of the world'."
    )
}

ALL_IDAS_SYMPTOMS = list(IDAS_SYMPTOM_DESCRIPTIONS.keys())

###############################################################################
# 2) Nemo-based LLM client
###############################################################################
scoring_model_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

###############################################################################
# 3) Final scoring function
###############################################################################
def score_conversation_final(conversation_text: str) -> List[dict]:
    """
    Single pass: produce a JSON array of symptom objects:
    [
      {
        "symptom": "Insomnia",
        "score": 60,
        "explanation": "...",
        "items": [
          {
            "snippet": "exact user text excerpt",
            "item": "the item or new item text",
            "explanation": "why matched"
          }
        ]
      },
      ...
    ]
    If none => []. 0..100 score.  No disclaimers, no code fences, no speculation.
    Also store new items to DB if they appear.
    """

    # 1) Fetch existing IDAS items from DB
    current_items_db = fetch_inventory_items_from_db()

    # 2) Flatten IDAS descriptions
    desc_lines = []
    for cat in ALL_IDAS_SYMPTOMS:
        desc = IDAS_SYMPTOM_DESCRIPTIONS[cat]
        desc_lines.append(f"- {cat}: {desc}")
    desc_block = "\n".join(desc_lines)

    # 3) Construct system instructions
    system_prompt = (
        "You are a mental health screening assistant. Only these IDAS-II categories exist:\n\n"
        f"{desc_block}\n\n"
        "We have these current items (symptom->list of items) from the DB. If user text doesn't match existing items, create a new one.\n"
        f"{json.dumps(current_items_db, indent=2)}\n\n"
        "Output must be JSON array of objects => { 'symptom','score','explanation','items':[...] }. "
        "score => integer 0..100. 'items' => list of { 'snippet','item','explanation' }. "
        "No disclaimers, no code fences, no speculation. If snippet triggers multiple symptoms, produce multiple objects. If none => []."
    )

    # 4) Provide conversation as user message
    user_prompt = f"Conversation:\n{conversation_text}\n\nReturn the final JSON array now."

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    # 5) Call the LLM
    try:
        response = scoring_model_client.chat.completions.create(
            model="nvidia/llama-3.1-nemotron-70b-instruct",
            messages=messages,
            temperature=0.0,
            top_p=0.6,
            max_tokens=2048,
            stream=False
        )
        content = response.choices[0].message.content.strip()

        # 6) Parse the JSON
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            print("[WARN] JSON decode error. LLM output was:")
            print(content)
            return []

        if not isinstance(parsed, list):
            print("[WARN] LLM output was not a JSON list => returning [].")
            return []

        # 7) Validate shape, store new items if needed
        final_result = []
        for obj in parsed:
            if (
                isinstance(obj, dict)
                and "symptom" in obj
                and "score" in obj
                and "explanation" in obj
                and "items" in obj
            ):
                s = obj["symptom"]
                if s not in ALL_IDAS_SYMPTOMS:
                    print(f"[WARN] LLM used invalid symptom '{s}' => skip.")
                    continue
                # Validate items
                items_list = obj["items"]
                if not isinstance(items_list, list):
                    continue

                refined_items = []
                new_items = []
                for it in items_list:
                    if (
                        isinstance(it, dict)
                        and "snippet" in it
                        and "item" in it
                        and "explanation" in it
                    ):
                        item_text = it["item"].strip()
                        # If item not found in current DB, let's store it
                        if s not in current_items_db or item_text not in current_items_db[s]:
                            new_items.append(item_text)
                        refined_items.append(it)

                # add new items
                for ni in new_items:
                    add_new_item_to_inventory(s, ni)

                obj["items"] = refined_items
                final_result.append(obj)

        return final_result

    except Exception as e:
        print("[ERROR] Nemo scoring failed:", e)
        return []

