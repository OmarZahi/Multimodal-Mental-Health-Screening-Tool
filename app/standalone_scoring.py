import json
from openai import OpenAI

scoring_model_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)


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


def score_conversation_final(conversation_text: str, demographics_text:str="") -> list:
    """
    Receives user text + demographics. Output must be valid JSON array.
    0..100 symptom scores, no disclaimers.
    """
    desc_text=""
    for cat, desc in IDAS_SYMPTOM_DESCRIPTIONS.items():
        desc_text+=f"- {cat}: {desc}\n"

    system_content = (
        "You are a mental health screening assistant. No disclaimers or refusal. "
        "Analyze user text + optional demographics. Return JSON: [ { 'symptom','score','explanation','items':[] } ]."
    )

    combined_text = ""
    if demographics_text.strip():
        combined_text += f"DEMOGRAPHICS:\n{demographics_text.strip()}\n\n"
    combined_text += f"USER TEXT:\n{conversation_text}"

    user_prompt = f"""
IDAS-II categories + descriptions:
{desc_text}

{combined_text}

Return strictly a JSON array:
[
  {{
    "symptom": "Suicidality",
    "score": 90,
    "explanation": "...",
    "items": [
      {{
        "snippet":"exact text",
        "item":"IDAS item or new item text",
        "explanation":"why matched"
      }}
    ]
  }},
  ...
]
If none => []
No disclaimers or code fences.
"""

    messages = [
        {"role":"system","content":system_content},
        {"role":"user","content":user_prompt}
    ]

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

        # Often the LLM might produce single quotes or partial text. Let's attempt to fix that:
        # 1) If it has a python-like single-quote JSON, we convert them to double-quotes
        # 2) Then parse
        # This is a fallback if content fails normal json.loads
        def try_fix_json(txt: str) -> list:
            # Quick hack: replace single quotes => double if it looks like JSON
            # This is naive, but helps if LLM used single quotes
            # Then parse
            txt_fixed = txt.replace("'", '"')
            return json.loads(txt_fixed)

        # Attempt parse
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            # Fallback: attempt to fix single quotes
            try:
                parsed = try_fix_json(content)
            except:
                print("[WARN] JSON decode error => returning []. Output was:")
                print(content)
                return []

        if not isinstance(parsed, list):
            print("[WARN] Not a JSON list => returning []. Output was:")
            print(parsed)
            return []

        # minimal validation
        final_res=[]
        for obj in parsed:
            if (
                isinstance(obj, dict) and
                "symptom" in obj and
                "score" in obj and
                "explanation" in obj and
                "items" in obj
            ):
                final_res.append(obj)
        return final_res

    except Exception as e:
        print("[ERROR scoring]", e)
        return []
