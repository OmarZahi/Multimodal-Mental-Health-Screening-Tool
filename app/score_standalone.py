import json
from collections import defaultdict
from openai import OpenAI

###############################################################################
# 1) Hardcode IDAS Dictionary
###############################################################################
IDAS_SYMPTOM_ITEMS = {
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
        "I wake up early and cannot get back to sleep",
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
# 2) Setup Nemo scoring model
###############################################################################
scoring_model_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"  # <-- Insert your actual key
)

###############################################################################
# 3) Prompt LLM to get item-symptom-score JSON
###############################################################################
def score_transcript(conversation_text: str) -> list:
    """
    1) Calls the LLM with the entire conversation + IDAS dictionary,
       requesting item-symptom-score-explanation.
    2) The model should also create new items if it finds a symptom not in IDAS.
    3) Returns a list of dicts:
       [
         { "item":"...","symptom":"...","score":1..5,"explanation":"..." },
         ...
       ]
    """
    # Example snippet for the model
    example_json = """
Example JSON output (multiple items):
[
  {
    "item": "I feel depressed",
    "symptom": "General Depression",
    "score": 4,
    "explanation": "User explicitly mentions feeling depressed frequently."
  },
  {
    "item": "I cry a lot",
    "symptom": "General Depression",
    "score": 3,
    "explanation": "User says they're tearful, not in IDAS, so add new item."
  }
]

If no symptom => []
JSON only, no other text.
"""

    system_prompt = {
        "role": "system",
        "content": (
            "You are a mental health symptom scoring assistant. "
            "Analyze the patient's entire conversation. "
            "Match IDAS items or create a new item if not found in IDAS. "
            "Assign severity from 1..5, with a 1-2 sentence explanation. "
            "Output valid JSON only, no extra text."
        )
    }

    user_prompt = f"""
IDAS items:
{json.dumps(IDAS_SYMPTOM_ITEMS, indent=2)}

Conversation:
{conversation_text}

Rules:
- If user text indicates a symptom that is not exactly in IDAS, create a new item in the appropriate symptom category.
- Score range = 1..5
- JSON only
- Include "explanation"
- Then end.

{example_json}
"""

    messages = [
        system_prompt,
        {"role": "user", "content": user_prompt},
    ]

    try:
        response = scoring_model_client.chat.completions.create(
            model="nvidia/llama-3.1-nemotron-70b-instruct",
            messages=messages,
            temperature=0.2,
            top_p=0.7,
            max_tokens=1024,
            stream=False
        )
        content = response.choices[0].message.content.strip()

        # Attempt to parse JSON
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            print("[WARN] JSON decode error. Output was:\n", content)
            return []

        if not isinstance(parsed, list):
            print("[WARN] Model output not a list => returning [].")
            return []

        # Validate + return
        final_entries = []
        for entry in parsed:
            if (
                isinstance(entry, dict)
                and "item" in entry
                and "symptom" in entry
                and "score" in entry
                and "explanation" in entry
            ):
                final_entries.append(entry)
        return final_entries

    except Exception as e:
        print("[ERROR] Nemo scoring failed:", e)
        return []


###############################################################################
# 4) Next: Summation & Normalization to 0..100
###############################################################################
def compute_symptom_scores(scored_entries: list) -> dict:
    """
    Input: e.g.
    [
      { "item": "I feel depressed", "symptom": "General Depression", "score":3, "explanation":"..." },
      { "item": "I cry a lot", "symptom": "General Depression", "score": 4, "explanation":"..." },
      { "item": "I avoid tight places", "symptom": "Claustrophobia", "score": 2, "explanation":"..." }
    ]

    1) If "item" is not in IDAS_SYMPTOM_ITEMS[symptom], we add it for next time (or you can store if you want).
    2) For each symptom, sum the item scores => symptom raw sum.
    3) Normalization:
       - If a symptom has M known items in IDAS + N new items added, total item count = M+N
       - Max possible sum = 5*(M+N)
       - normalized = (raw_sum / [5*(M+N)]) * 100
    Returns a dict of final symptom => normalized score
    """
    # 1) Possibly add new items to IDAS
    #    We'll do it in memory. If you want to store permanently, you can write to a JSON file.
    for entry in scored_entries:
        item = entry["item"]
        symptom = entry["symptom"]
        if symptom not in IDAS_SYMPTOM_ITEMS:
            IDAS_SYMPTOM_ITEMS[symptom] = []
        if item not in IDAS_SYMPTOM_ITEMS[symptom]:
            IDAS_SYMPTOM_ITEMS[symptom].append(item)

    # 2) Sum item-level scores by symptom
    symptom_scores_raw = defaultdict(float)
    symptom_items_count = defaultdict(int)

    # We'll track how many total items each symptom now has
    # because each item can be scored from 1..5 => max for each item is 5.
    # So max sum for that symptom is (count_of_items * 5).
    # Because we might have just added new items in step #1.
    for s in IDAS_SYMPTOM_ITEMS:
        symptom_items_count[s] = len(IDAS_SYMPTOM_ITEMS[s])

    for entry in scored_entries:
        s = entry["symptom"]
        sc = entry["score"]
        symptom_scores_raw[s] += sc  # sum up

    # 3) Compute normalized scores
    final_symptom_scores = {}
    for s in symptom_scores_raw:
        raw_sum = symptom_scores_raw[s]
        item_count = symptom_items_count[s]
        max_sum = item_count * 5.0
        normalized = (raw_sum / max_sum) * 100.0 if max_sum > 0 else 0.0
        final_symptom_scores[s] = round(normalized, 2)

    return final_symptom_scores


###############################################################################
# 5) Example usage
###############################################################################
if __name__ == "__main__":
    conversation_path = "Suizie.txt"  # e.g. the user’s conversation
    try:
        with open(conversation_path, "r", encoding="utf-8") as f:
            conversation_text = f.read()
        # 1) LLM-based scoring
        scored_list = score_transcript(conversation_text)
        print("LLM raw output:\n", json.dumps(scored_list, indent=2))

        # 2) Summation & normalization
        final_scores = compute_symptom_scores(scored_list)
        print("\nFinal symptom scores (0-100):")
        for s, val in final_scores.items():
            print(f"  {s} => {val}%")

    except FileNotFoundError:
        print(f"No file named '{conversation_path}' found. Please provide a conversation text file.")
