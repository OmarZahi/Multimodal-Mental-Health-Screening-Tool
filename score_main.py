import json
from collections import defaultdict
from openai import OpenAI
import math
from scipy.stats import pearsonr
from fuzzywuzzy import process
import warnings

warnings.filterwarnings("ignore", message="Using slow pure-python SequenceMatcher.*")

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

IDAS = {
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

REVERSE_KEYED_ITEMS = [
    "I looked forward to things with enjoyment",
    "I felt like I had a lot of energy"
]

item_to_symptoms = defaultdict(list)
for symptom, items in IDAS.items():
    for it in items:
        item_to_symptoms[it].append(symptom)

def initialize_scores(symptoms_dict):
    item_scores = {item: 0 for items in symptoms_dict.values() for item in items}
    symptom_scores = {symptom: 0 for symptom in symptoms_dict.keys()}
    max_symptom_scores = {}
    for symptom, items in symptoms_dict.items():
        max_symptom_scores[symptom] = len(items)*5
    return item_scores, symptom_scores, max_symptom_scores

def update_scores(item_scores, symptom_scores, ai_response, reverse_keyed_items, item_to_symptoms, max_symptom_scores, match_threshold=80):
    for entry in ai_response:
        if not isinstance(entry, dict):
            continue
        item = entry.get("item")
        symptom = entry.get("symptom")
        score = entry.get("score", 0)

        if not all([item, symptom, score]):
            continue

        matched_item, match_score = process.extractOne(item, item_scores.keys())
        if match_score >= match_threshold:
            item = matched_item
        else:
            if symptom in IDAS:
                existing_new_items = [itm for itm in item_to_symptoms if symptom in item_to_symptoms[itm] and itm not in IDAS[symptom]]
                if len(existing_new_items) < 1:
                    item_scores[item] = 0
                    item_to_symptoms[item].append(symptom)
                    max_symptom_scores[symptom] += 5
                else:
                    continue
            else:
                continue

        if symptom not in item_to_symptoms[item]:
            continue

        try:
            score = int(score)
            if 1 <= score <= 5:
                if item in reverse_keyed_items:
                    score = 6 - score
                item_scores[item] = score
        except ValueError:
            pass

    for symptom in symptom_scores:
        associated_items = [itm for itm in item_to_symptoms if symptom in item_to_symptoms[itm]]
        symptom_scores[symptom] = sum(item_scores.get(itm, 0) for itm in associated_items)

    return item_scores, symptom_scores, max_symptom_scores

def score_conversation(conversation, retries=3):
    gemma_prompt = f'''
You are analyzing a patient's conversation for mental health symptoms.

Instructions:
- If user indicates symptoms, match them to closest IDAS items.
- Assign severity 1-5.
- Always include "explanation" (1-2 sentences) for why that score.
- If no symptom, return [].
- JSON only: [{{"item":"...","symptom":"...","score":int,"explanation":"..."}}] or []

IDAS:
{json.dumps(IDAS, indent=4)}

Conversation:
{conversation}

JSON only.
'''

    messages = [
        {"role": "user", "content": gemma_prompt}
    ]

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model="google/gemma-2-9b-it",
                messages=messages,
                temperature=0.3,
                top_p=0.9,
                max_tokens=512,
                stream=False
            )
            complete_content = response.choices[0].message.content.strip()
            try:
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
                        entry["symptom"] in IDAS and
                        isinstance(entry["score"], int) and
                        1 <= entry["score"] <= 5):
                        valid_ai_scores.append(entry)
                return valid_ai_scores
            except json.JSONDecodeError:
                continue
        except Exception:
            continue
    return []
