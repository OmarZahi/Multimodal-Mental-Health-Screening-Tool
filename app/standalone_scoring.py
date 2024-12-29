import json
from openai import OpenAI

###############################################################################
# 1) Hardcode IDAS dictionary + short descriptions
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

# Example known IDAS items (shortened). You can place your full items dictionary:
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
# 2) Nemo-based LLM client
###############################################################################
scoring_model_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

###############################################################################
# 3) Single-pass function: 0..100 severity, strictly valid JSON
###############################################################################
def score_conversation_final(conversation_text: str) -> list:
    """
    Instruct LLM to produce a JSON array of symptom-level objects:
    [
      {
        "symptom": "Insomnia",
        "score": 60,
        "explanation": "short reason from user text only",
        "items": [
          {
            "snippet": "the exact user text excerpt, no extra",
            "item": "the IDAS item or new item if not found",
            "explanation": "why matched"
          }
        ]
      },
      ...
    ]
    If no recognized => []
    No disclaimers, no extra text, no code fences.
    """

    # Flatten the descriptions
    desc_text = ""
    for cat, desc in IDAS_SYMPTOM_DESCRIPTIONS.items():
        desc_text += f"- {cat}: {desc}\n"

    # Flatten the IDAS categories for user reference
    all_symptoms = list(IDAS_SYMPTOM_ITEMS.keys())

    system_content = (
        "You are a mental health screening assistant. "
        "You have IDAS-II categories + descriptions:\n\n"
        f"{desc_text}\n"
        "You also have a set of known items for each category. If user text doesn't match "
        "an existing item exactly, create a new item under that category.\n\n"
        "Rules:\n"
        "1. Output must be valid JSON array. No disclaimers, no code fences, no extra text.\n"
        "2. Each array entry => { 'symptom','score','explanation','items':[] }.\n"
        "3. 'score' => integer 0..100 representing entire symptom severity.\n"
        "4. 'explanation' => a short reason referencing direct user text only (no speculation).\n"
        "5. 'items' => a list of { 'snippet','item','explanation' }, with direct user snippet.\n"
        "6. No new categories outside the known IDAS.\n"
        "7. Don't interpret things that wasn't directly mentioned. Stick with what is mentioned.\n"
        "8. Don't overexaggerate the severity of the symptoms. Be optimized and balanced.\n"
        "9. Consider well-being symptom if inferred in text. Don't neglect it\n"
        "If none => [] only."
    )

    user_prompt = f"""
IDAS categories (no new):
{json.dumps(all_symptoms, indent=2)}

IDAS items for each category:
{json.dumps(IDAS_SYMPTOM_ITEMS, indent=2)}

Conversation:
{conversation_text}

Output a JSON array with strictly:
[
  {{
    "symptom": "...",
    "score": 0..100,
    "explanation": "...",
    "items": [
      {{
        "snippet": "exact user text excerpt",
        "item": "IDAS item or new item text",
        "explanation": "short reason"
      }}
    ]
  }},
  ...
]

No disclaimers, no code fences.
If no recognized => []
"""

    # Make the chat completions call
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_prompt}
    ]

    try:
        response = scoring_model_client.chat.completions.create(
            model="nvidia/llama-3.1-nemotron-70b-instruct",
            messages=messages,
            temperature=0.0,   # minimal creativity
            top_p=0.6,
            max_tokens=2048,
            stream=False
        )
        content = response.choices[0].message.content.strip()

        # Attempt to parse
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            print("[WARN] JSON decode error. Output was:")
            print(content)
            return []

        if not isinstance(parsed, list):
            print("[WARN] Output not a JSON array => returning [].")
            return []

        # Quick shape validation
        final_res = []
        for obj in parsed:
            if (
                isinstance(obj, dict)
                and "symptom" in obj
                and "score" in obj
                and "explanation" in obj
                and "items" in obj
            ):
                # check symptom is in IDAS
                s = obj["symptom"]
                if s not in IDAS_SYMPTOM_ITEMS:
                    print(f"[WARN] LLM used invalid symptom: {s}")
                    continue
                # items must be a list
                items_list = obj["items"]
                if not isinstance(items_list, list):
                    continue
                refined_items = []
                for it in items_list:
                    if (
                        isinstance(it, dict)
                        and "snippet" in it
                        and "item" in it
                        and "explanation" in it
                    ):
                        refined_items.append(it)
                obj["items"] = refined_items
                final_res.append(obj)

        return final_res

    except Exception as e:
        print("[ERROR]", e)
        return []

###############################################################################
# 4) Example usage
###############################################################################
if __name__ == "__main__":
    # Example: read from "Patient.txt"
    FILENAME = "Mayesha.txt"
    try:
        with open(FILENAME, "r", encoding="utf-8") as f:
            conversation_text = f.read()

        results = score_conversation_final(conversation_text)

        print("\nFinal JSON output:\n", json.dumps(results, indent=2))

    except FileNotFoundError:
        print(f"File not found: {FILENAME}")
