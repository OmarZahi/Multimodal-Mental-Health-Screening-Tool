# score_main.py

import json
from fuzzywuzzy import process

# RAG pipeline references (if needed for add_new_item_to_inventory, etc.)
from rag_pipeline import (
    inventory_collection,
    add_new_item_to_inventory,
    embed_text_with_ollama,
    fetch_inventory_items_from_db
)

from openai import OpenAI

###############################################################################
# 1) IDAS SYMPTOM & DESCRIPTION Definitions (as functions)
###############################################################################
def IDAS_SYMPTOM_DESCRIPTIONS():
    """
    Returns a dictionary of known IDAS symptom categories -> descriptions.
    """
    return {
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
            "oneself. Possibly believing the world would be better off without them."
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
        "Well-being": (
            "Feelings of contentment, satisfaction, and happiness; a general sense of optimism and "
            "positivity about life; ability to manage stress effectively and maintain healthy relationships; "
            "often associated with emotional stability and a balanced perspective on challenges and successes."
        ),
        "Mania": (
            "Periods of abnormally elevated mood, energy, and activity levels; feelings of grandiosity, "
            "inflated self-esteem, and heightened creativity; impulsive behavior, racing thoughts, and reduced need "
            "for sleep; often accompanied by irritability or agitation when goals are unmet or challenged."
        ),
        "Euphoria": (
            "A state of intense happiness, joy, or elation; feelings of boundless energy and optimism; "
            "a sense of invincibility or being 'on top of the world'; may sometimes occur in response to positive events "
            "or artificially induced by substances or psychological states."
        )
    }

def IDAS_SYMPTOM_ITEMS():
    """
    Returns a dict: { "SymptomName": [list_of_possible_items], ... }
    with your known IDAS items for each category.
    """
    return {
        "General Depression": [
            "I do not have much of an appetite",
            "I have little interest in my usual hobbies and activities",
            "I feel fidgety, restless",
            "I feel exhausted",
            "I feel depressed",
            "I have trouble making up my mind",
            "I have trouble falling asleep",
            "I have thoughts of suicide",
            "I blame myself for things",
            "I feel like eating less than usual",
            "It takes a lot of effort for me to get going",
            "I feel inadequate",
            "I feel discouraged about things",
            "I find myself worrying all the time",
            "I sleep very poorly",
            "I think about hurting myself",
            "I talk more slowly than usual",
            "I have trouble concentrating"
        ],
        "Dysphoria": [
            "I have little interest in my usual hobbies and activities",
            "I feel fidgety, restless",
            "I feel depressed",
            "I have trouble making up my mind",
            "I blame myself for things",
            "I feel inadequate",
            "I feel discouraged about things",
            "I find myself worrying all the time",
            "I talk more slowly than usual",
            "I have trouble concentrating"
        ],
        "Lassitude": [
            "I feel exhausted",
            "I sleep more than usual",
            "It takes a lot of effort for me to get going",
            "I have trouble waking up in the morning",
            "I feel much worse in the morning than later in the day",
            "I feel drowsy, sleepy"
        ],
        "Insomnia": [
            "I sleep less than usual",
            "I have trouble falling asleep",
            "I wake up early and could not get back to sleep",
            "I wake up much earlier than usual",
            "I wake up frequently during the night",
            "I sleep very poorly"
        ],
        "Suicidality": [
            "I have thoughts of suicide",
            "I cut or burn myself on purpose",
            "I think that the world would be better off without me",
            "I hurt myself purposely",
            "I think about my own death",
            "I think about hurting myself"
        ],
        "Appetite Loss": [
            "I do not have much of an appetite",
            "I feel like eating less than usual",
            "I do not feel much like eating"
        ],
        "Appetite Gain": [
            "I think a lot about food",
            "I eat when I wasn't hungry",
            "I eat more than usual"
        ],
        "Well-Being": [
            "I feel optimistic",
            "I am proud of myself",
            "I feel that I had accomplished a lot",
            "I look forward to things with enjoyment",
            "I feel hopeful about the future",
            "I feel that I had a lot to look forward to",
            "I feel like I had a lot of energy",
            "I feel elated for no special reason",
            "I feel that I could do things that other people couldn't"
        ],
        "Ill Temper": [
            "I am furious",
            "I feel like breaking things",
            "I feel enraged",
            "Little things make me mad",
            "I lose my temper and yell at people"
        ],
        "Mania": [
            "I keep racing from one activity to the next",
            "I speak so rapidly that others could not understand me",
            "It feels like my mind was moving 'a mile a minute'",
            "My thoughts jump rapidly from one idea to another",
            "My thoughts are moving so quickly it is hard to keep up",
            "I have so much energy it is hard for me to sit still",
            "I have much more energy than usual"
        ],
        "Euphoria": [
            "I feel elated for no special reason",
            "I feel like I was 'on top of the world'",
            "I have so much energy it was hard for me to sit still",
            "I have much more energy than usual"
        ],
        "Panic": [
            "I feel a pain in my chest",
            "I feel dizzy or lightheaded",
            "I am trembling or shaking",
            "I feel faint",
            "My heart is racing or pounding",
            "I have a very dry mouth",
            "I am short of breath",
            "I feel like I was choking"
        ],
        "Social Anxiety": [
            "I feel self-conscious knowing that others are watching me",
            "I am worried about embarrassing myself socially",
            "I become anxious in a crowded public setting",
            "I find it difficult to make eye contact with people",
            "I find it difficult to talk with people I do not know well",
            "I am anxious about talking in public"
        ],
        "Claustrophobia": [
            "I avoid small spaces",
            "I am afraid of getting trapped in a crowd",
            "I feel anxious in small spaces",
            "I am afraid of tunnels",
            "I avoid tight, enclosed spaces"
        ],
        "Traumatic Intrusions": [
            "I have disturbing thoughts of something bad that happened to me",
            "I have nightmares that reminded me of something bad that happened",
            "I have memories of something scary that happened",
            "I get upset thinking about something bad that happened"
        ],
        "Traumatic Avoidance": [
            "I try not to think about bad things from my past",
            "I avoid situations that bring up bad memories",
            "I avoid talking about bad experiences from my past",
            "I try to ignore upsetting memories"
        ],
        "Checking": [
            "I check things over and over again",
            "I find myself checking things, even though I know it isn't necessary",
            "I feel the urge to check to make sure I have done something"
        ],
        "Ordering": [
            "I rearrange things so that they are in a certain order",
            "I feel the urge to rearrange things so that they were 'just right'",
            "I follow the same, fixed order in performing everyday tasks",
            "I feel compelled to follow certain rituals",
            "I have little rituals or habits that take up a lot of my time"
        ],
        "Cleaning": [
            "I wash my hands excessively",
            "I worry a lot about germs",
            "I avoid handling dirty things",
            "I avoid using public restrooms",
            "I have difficulty touching something that was dirty",
            "I use an object (such as a towel) so I could avoid touching something directly",
            "I have to clean myself because I feel contaminated"
        ]
    }


###############################################################################
# 2) Initialize & Update Scores
###############################################################################
def initialize_scores(inventory_dict: dict):
    """
    Creates item_scores and symptom_scores from your dictionary: {symptom -> [items]}.
    E.g. item_scores = { "I feel sad": 0, "I feel depressed": 0, ... }
         symptom_scores = { "Dysphoria": 0, "General Depression": 0, ... }
    """
    item_scores = {}
    symptom_scores = {}
    for symptom, items in inventory_dict.items():
        for it in items:
            item_scores[it] = 0
        symptom_scores[symptom] = 0
    return item_scores, symptom_scores


def update_scores(
    item_scores: dict,
    symptom_scores: dict,
    ai_response: list,
    reverse_keyed_items: list,
    item_to_symptoms: dict
):
    """
    ai_response: list of dicts, e.g.:
      [
        {
          "symptom": "Dysphoria",
          "item": "I feel sad",
          "score": 3,  # (1..5)
          "explanation": "Some reason from the LLM"
        },
        ...
      ]

    - We store partial item-level scores,
    - If a new item is discovered => add to DB + item_scores + item_to_symptoms.
    """
    for entry in ai_response:
        item = entry.get("item")
        symptom = entry.get("symptom")
        score = entry.get("score", 0)

        if not (item and symptom):
            continue

        # Attempt fuzzy match with existing items
        matched_item, match_score = process.extractOne(item, item_scores.keys()) if item_scores else (None, 0)
        if match_score >= 80:
            # Use the matched item
            item = matched_item
        else:
            # It's a new item => store in DB & local structures
            add_new_item_to_inventory(symptom, item)
            item_scores[item] = 0
            if item not in item_to_symptoms:
                item_to_symptoms[item] = []
            if symptom not in item_to_symptoms[item]:
                item_to_symptoms[item].append(symptom)

        # Reverse-coded logic
        if item in reverse_keyed_items:
            score = 6 - score

        # Clip or accept 1..5
        if isinstance(score, int) and 1 <= score <= 5:
            item_scores[item] = score
        else:
            # If out of range or non-int, clamp to [1..5]
            item_scores[item] = max(1, min(score, 5)) if isinstance(score, int) else 1

    # Recompute symptom-level sums
    for s in symptom_scores.keys():
        total = 0
        for it, syms in item_to_symptoms.items():
            if s in syms:
                total += item_scores.get(it, 0)
        symptom_scores[s] = total

    return item_scores, symptom_scores


###############################################################################
# 3) Example Usage (Optional Test)
###############################################################################
if __name__ == "__main__":
    # Just an example test usage
    base_items = IDAS_SYMPTOM_ITEMS()
    item_scores, symptom_scores = initialize_scores(base_items)

    # Suppose an AI response:
    ai_mock = [
      {
        "symptom": "Dysphoria",
        "item": "I feel depressed",
        "score": 3,
        "explanation": "User mentions feeling depressed or sad"
      },
      {
        "symptom": "Social Anxiety",
        "item": "I find it difficult to make eye contact with people",
        "score": 4,
        "explanation": "User anxious about social situations"
      }
    ]

    # Build item->sym map from base_items
    item_to_sym = {}
    for s, items_list in base_items.items():
        for it_ in items_list:
            if it_ not in item_to_sym:
                item_to_sym[it_] = []
            item_to_sym[it_].append(s)

    reverse_keyed_items = []

    # Update scores
    item_scores, symptom_scores = update_scores(
        item_scores,
        symptom_scores,
        ai_mock,
        reverse_keyed_items,
        item_to_sym
    )

    print("Item scores:", item_scores)
    print("Symptom scores:", symptom_scores)
