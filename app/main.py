import os
import json
import io
import numpy as np
import matplotlib.pyplot as plt

from typing import List
from collections import defaultdict
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates

# RAG pipeline & scoring
from rag_pipeline import (
    initialize_ollama_rag_data,
    query_collection_ollama,
    embed_text_with_ollama,
    conversation_collection,
    inventory_collection
)
from score_main import (
    score_conversation,
    update_scores,
    fetch_inventory_items,
    initialize_scores
)

# Example LLM clients
from openai import OpenAI

###############################################################################
# 1. LLM Clients
#    - Gemma for conversation (user <-> Gemma)
#    - Nemo for scoring behind the scenes
###############################################################################
conversation_model_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"  # Gemma for chat
)

scoring_model_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"   # Nemo for scoring
)

###############################################################################
# 2. Initialize the RAG data
###############################################################################
initialize_ollama_rag_data()

###############################################################################
# 3. FastAPI & Jinja2
###############################################################################
app = FastAPI()
templates = Jinja2Templates(directory="templates")

###############################################################################
# 4. Storing conversation in Chroma
###############################################################################
def store_message_in_db(message_text: str, role: str, msg_id: str):
    if not message_text.strip():
        return
    emb = embed_text_with_ollama(message_text)
    conversation_collection.add(
        documents=[message_text],
        metadatas=[{"role": role}],
        ids=[msg_id],
        embeddings=[emb]
    )

def get_relevant_conversation(k: int = 9) -> str:
    """
    We use k=9 to avoid the "requested 100 but only have 9" warning from Chroma.
    """
    query = "Summarize the entire conversation."
    docs = query_collection_ollama(query, "conversation_data", k=k)
    return "\n".join(docs)

###############################################################################
# 5. Global conversation state
###############################################################################
chat_responses = []
# Gemma conversation log: strictly user->assistant
gemma_chat_log = []

# Scoring data
item_scores = {}
symptom_scores = {}
max_symptom_scores = {}
symptom_explanations = defaultdict(list)

###############################################################################
# 6. Gemma instructions embedded in the first user message
###############################################################################
gemma_instructions = """
You are a mental health screening assistant (Gemma). Respond with exactly ONE short sentence or question, never more.

Rules:
- Be brief, friendly, natural.
- No disclaimers or external lines.
- Ask open-ended questions, avoid yes/no.
- If user mentions symptoms or feelings, gently acknowledge and ask open-ended follow-ups.
- If user expresses suicidal thoughts, gently encourage them to share more (no external resources).
- If user is vague, ask them openly in one short open-ended sentence.
- Once everything is fully scored, end with a short warm acknowledgment.
""".strip()

gemma_greeting = """
[Internal Note: Do not include this note in your response.]

Open with a short, warm greeting that encourages the user to share more.
No disclaimers or external lines, just a greeting.
""".strip()

###############################################################################
# 7. Home page
###############################################################################
@app.get("/", response_class=HTMLResponse)
async def chat_page(request: Request):
    return templates.TemplateResponse(
        "home.html",
        {"request": request, "chat_responses": chat_responses}
    )

###############################################################################
# 8. WebSocket: user <-> Gemma, Nemo behind the scenes for scoring
###############################################################################
@app.websocket("/ws")
async def chat(websocket: WebSocket):
    await websocket.accept()

    global chat_responses, gemma_chat_log
    global item_scores, symptom_scores, max_symptom_scores, symptom_explanations

    # We'll store any extra "prompt" from Nemo that Gemma should mention
    pending_nemo_prompt = ""

    try:
        while True:
            # 1) Receive user message
            user_input = await websocket.receive_text()
            chat_responses.append(user_input)
            user_msg_id = f"user-{len(chat_responses)}"

            # 2) If it's the first user message, embed instructions & greeting
            if not gemma_chat_log:
                combined_msg = (
                    f"{gemma_instructions}\n\n"
                    f"{gemma_greeting}\n\n"
                    f"User says: {user_input}"
                )
                gemma_chat_log.append({"role": "user", "content": combined_msg})
                store_message_in_db(combined_msg, "user", user_msg_id)
            else:
                # Subsequent user messages
                gemma_chat_log.append({"role": "user", "content": user_input})
                store_message_in_db(user_input, "user", user_msg_id)

            # 3) Gemma responds
            #    If Nemo had some extra text to mention, we'll append it after we get Gemma's raw response
            response = conversation_model_client.chat.completions.create(
                model="google/gemma-2-9b-it",  # Example gemma model
                messages=gemma_chat_log,
                temperature=0.1,   # must be > 0
                top_p=0.5,
                max_tokens=100,
                stream=True
            )

            gemma_raw_response = ""
            for chunk in response:
                c = chunk.choices[0].delta.content
                if c:
                    gemma_raw_response += c

            # If Nemo has something to add, append it
            if pending_nemo_prompt:
                gemma_raw_response += f"\n{pending_nemo_prompt}"
                pending_nemo_prompt = ""

            # Send Gemma's final text to the user
            await websocket.send_text(gemma_raw_response)
            chat_responses.append(gemma_raw_response)
            gemma_chat_log.append({"role": "assistant", "content": gemma_raw_response})

            # 4) Nemo scoring behind the scenes
            #    We save partial scores each time, so the T-Score graph is updated
            conversation_text = get_relevant_conversation()
            nemo_scores = score_conversation(conversation_text, scoring_model_client, inventory_collection)

            if nemo_scores:
                if not item_scores and not symptom_scores and not max_symptom_scores:
                    inv_items = fetch_inventory_items()
                    item_scores, symptom_scores, max_symptom_scores = initialize_scores(inv_items)

                inv_items = fetch_inventory_items()
                item_to_symptoms = defaultdict(list)
                for s, items in inv_items.items():
                    for it in items:
                        item_to_symptoms[it].append(s)

                # Actually update the item/symptom scores
                item_scores, symptom_scores, max_symptom_scores = update_scores(
                    item_scores,
                    symptom_scores,
                    nemo_scores,
                    reverse_keyed_items=[],
                    item_to_symptoms=item_to_symptoms,
                    max_symptom_scores=max_symptom_scores
                )

                # Collect explanations
                for entry in nemo_scores:
                    s = entry["symptom"]
                    sc = entry["score"]
                    it = entry["item"]
                    e = entry.get("explanation", "")
                    symptom_explanations[s].append({
                        "item": it,
                        "score": sc,
                        "explanation": e
                    })

                # Check if everything is scored
                all_items_scored = all(val > 0 for val in item_scores.values())
                if not all_items_scored:
                    # Nemo says we need more info about some symptoms
                    unscored_items = [it for it, val in item_scores.items() if val == 0]
                    unscored_symptoms = set()
                    for it in unscored_items:
                        if it in item_to_symptoms:
                            for sy in item_to_symptoms[it]:
                                unscored_symptoms.add(sy)

                    if unscored_symptoms:
                        # We'll store Nemo's note in pending_nemo_prompt
                        # So next time the user messages, Gemma can mention it
                        pending_nemo_prompt = (
                            f"[Nemo: We still need info about {', '.join(unscored_symptoms)}."
                            " Please ask one short open-ended question.]"
                        )
                else:
                    # All done scoring
                    pending_nemo_prompt = (
                        "[Nemo: All items are scored. Give a short warm acknowledgment.]"
                    )

                # We also now SAVE partial scores so the /graph can show them
                _save_current_scores(item_scores, symptom_scores, symptom_explanations)

                # If you want to break conversation after everything is scored:
                if all_items_scored:
                    break

    except Exception as e:
        print("WebSocket error:", e)
        await websocket.close()


###############################################################################
# 9. Helpers to save partial or final scores
###############################################################################
def _save_current_scores(item_scores_dict, symptom_scores_dict, explanations_dict):
    """
    Save partial or final scores to JSON so the T-Score graph is updated.
    """
    total_score = sum(symptom_scores_dict.values())
    if total_score > 0:
        for s in symptom_scores_dict:
            symptom_scores_dict[s] = (symptom_scores_dict[s] / total_score) * 100
    else:
        for s in symptom_scores_dict:
            symptom_scores_dict[s] = 0

    with open('symptom_scores.json', 'w') as f:
        json.dump(symptom_scores_dict, f, indent=4)

    symptom_details = {}
    for s in explanations_dict:
        symptom_details[s] = {
            "score": symptom_scores_dict.get(s, 0),
            "items": explanations_dict[s]
        }
    with open('symptom_details.json', 'w') as f:
        json.dump(symptom_details, f, indent=4)

###############################################################################
# 10. Graph & Score endpoints
###############################################################################
@app.get("/graph", response_class=HTMLResponse)
async def graph(request: Request):
    return templates.TemplateResponse("graph.html", {"request": request})

@app.get("/graph_image")
async def graph_image():
    # We load partial or final symptom_scores
    try:
        with open('symptom_scores.json', 'r') as f:
            current_scores = json.load(f)
    except:
        current_scores = {"No Data": 0}

    symptoms = list(current_scores.keys())
    scores = list(current_scores.values())

    plt.figure(figsize=(12, 6))
    colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(symptoms)))
    plt.bar(symptoms, scores, color=colors)
    plt.xticks(rotation=90)
    plt.xlabel('Symptoms')
    plt.ylabel('Scores (Sum = 100)')
    plt.title('Symptom Distribution (Partial or Final)')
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
