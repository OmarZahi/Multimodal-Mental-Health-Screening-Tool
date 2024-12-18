from fastapi import FastAPI, Request, WebSocket
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
import io
import json
import matplotlib.pyplot as plt
from score_main import (
    initialize_scores,
    update_scores,
    score_conversation,
    IDAS,
    REVERSE_KEYED_ITEMS,
    item_to_symptoms
)
from openai import OpenAI
import numpy as np

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

app = FastAPI()
templates = Jinja2Templates(directory="templates")

chat_responses = []
item_scores, symptom_scores, max_symptom_scores = initialize_scores(IDAS)
symptom_explanations = {symptom: [] for symptom in IDAS.keys()}

# The system prompt for normal conversation
base_system_prompt = '''
You are a mental health screening assistant. Respond always with exactly ONE short sentence or ONE short question, never more.

Rules:
- Be brief, human, natural.
- No disclaimers, no external help lines.
- Ask open-ended questions that encourage more detailed sharing.
- Avoid yes/no questions.
- If user mentions symptoms or feelings, gently acknowledge and ask open-ended follow-ups.
- If user expresses suicidal thoughts, gently encourage them to share more feelings (no external resources).
- If user is vague, ask them openly to describe more in one short open-ended sentence.
- Once all is scored, end with a short warm acknowledgment.
'''

# The system prompt for the first greeting only
greeting_prompt = '''
[Internal Note: Do not include this note in your response.]

This is the first user message. Please respond with one short, warm, human greeting to welcome the user, encouraging them to share more.
No external help lines, no disclaimers, just a simple warm greeting.
'''

chat_log = [{'role': 'system', 'content': base_system_prompt}]

@app.get("/", response_class=HTMLResponse)
async def chat_page(request: Request):
    return templates.TemplateResponse("home.html", {"request": request, "chat_responses": chat_responses})

@app.websocket("/ws")
async def chat(websocket: WebSocket):
    await websocket.accept()

    global item_scores, symptom_scores, max_symptom_scores, symptom_explanations
    first_user_message = True  # Track if we've received the first user msg

    try:
        while True:
            user_input = await websocket.receive_text()
            chat_responses.append(user_input)

            # Determine if this is the very first user message
            user_messages_count = sum(1 for m in chat_log if m['role'] == 'user')
            chat_log.append({'role': 'user', 'content': user_input})

            if user_messages_count == 0:
                # First user message ever: produce a greeting
                chat_log.append({'role': 'system', 'content': greeting_prompt})

                response = client.chat.completions.create(
                    model="nvidia/llama-3.1-nemotron-70b-instruct",
                    messages=chat_log,
                    temperature=0.0,
                    top_p=0.5,
                    max_tokens=50,
                    stream=True
                )

                ai_response = ''
                for chunk in response:
                    content = chunk.choices[0].delta.content
                    if content:
                        ai_response += content
                        await websocket.send_text(content)

                chat_responses.append(ai_response)
                chat_log.append({'role': 'assistant', 'content': ai_response})
                # After greeting, remove the greeting_prompt from chat_log or leave it; leaving won't hurt.
                # Next iterations will use the normal logic.
                continue

            # Normal logic after first greeting:
            # Score conversation so far
            conversation_text = '\n'.join([entry['content'] for entry in chat_log if entry['role'] == 'user'])
            ai_scores = score_conversation(conversation_text)

            # Update scores if we got any
            if ai_scores is not None and len(ai_scores) > 0:
                item_scores, symptom_scores, max_symptom_scores = update_scores(
                    item_scores,
                    symptom_scores,
                    ai_scores,
                    REVERSE_KEYED_ITEMS,
                    item_to_symptoms,
                    max_symptom_scores
                )
                for entry in ai_scores:
                    symptom = entry['symptom']
                    explanation = entry.get('explanation', '')
                    score = entry['score']
                    item = entry['item']
                    symptom_explanations[symptom].append({
                        "item": item,
                        "score": score,
                        "explanation": explanation
                    })

            all_items_scored = all(score_val > 0 for score_val in item_scores.values())

            if not all_items_scored:
                unscored_items = [itm for itm, val in item_scores.items() if val == 0]
                unscored_symptoms = set()
                for itm in unscored_items:
                    unscored_symptoms.update(item_to_symptoms[itm])
                if unscored_symptoms:
                    unscored_prompt = f"""
[Internal Note: Do not include this note in your response.]

You still need info about: {', '.join(unscored_symptoms)}.
Ask one very short open-ended question encouraging the user to share more.
"""
                    chat_log.append({'role': 'system', 'content': unscored_prompt})
            else:
                conclusion_prompt = """
[Internal Note: Do not include this note in your response.]

All items scored. Respond with one short warm acknowledgment only.
"""
                chat_log.append({'role': 'system', 'content': conclusion_prompt})

            # Get AI response streaming
            response = client.chat.completions.create(
                model="nvidia/llama-3.1-nemotron-70b-instruct",
                messages=chat_log,
                temperature=0.0,
                top_p=0.5,
                max_tokens=100,
                stream=True
            )

            ai_response = ''
            for chunk in response:
                content = chunk.choices[0].delta.content
                if content:
                    ai_response += content
                    await websocket.send_text(content)

            chat_responses.append(ai_response)
            chat_log.append({'role': 'assistant', 'content': ai_response})

            if all_items_scored:
                # Normalize and save
                total_score = sum(symptom_scores.values())
                if total_score > 0:
                    for s in symptom_scores:
                        symptom_scores[s] = (symptom_scores[s]/total_score)*100
                else:
                    for s in symptom_scores:
                        symptom_scores[s] = 0

                with open('symptom_scores.json', 'w') as f:
                    json.dump(symptom_scores, f, indent=4)

                symptom_details = {}
                for symptom in symptom_explanations:
                    symptom_details[symptom] = {
                        "score": symptom_scores[symptom],
                        "items": symptom_explanations[symptom]
                    }

                with open('symptom_details.json', 'w') as f:
                    json.dump(symptom_details, f, indent=4)

                break

    except Exception as e:
        print("WebSocket error:", e)


@app.get("/graph", response_class=HTMLResponse)
async def graph(request: Request):
    return templates.TemplateResponse("graph.html", {"request": request})

@app.get("/graph_image")
async def graph_image():
    global symptom_scores

    if not symptom_scores:
        symptom_scores = {symptom: 0 for symptom in IDAS.keys()}

    symptoms = list(symptom_scores.keys())
    scores = list(symptom_scores.values())

    plt.figure(figsize=(12, 6))
    colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(symptoms)))
    plt.bar(symptoms, scores, color=colors)
    plt.xticks(rotation=90)
    plt.xlabel('Symptoms')
    plt.ylabel('Scores (Sum = 100)')
    plt.title('Symptom Distribution')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")

@app.get("/current_scores")
async def current_scores():
    try:
        with open('symptom_details.json', 'r') as f:
            details = json.load(f)
        return JSONResponse(content=details)
    except:
        return JSONResponse(content={"error": "No details available"}, status_code=404)
