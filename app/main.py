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

import chromadb
from chromadb.config import Settings

from score_main import (
    score_conversation,
    update_scores,
    fetch_inventory_items
)

from embedding import OllamaEmbeddingFunction

from rag_pipeline import (
    initialize_ollama_rag_data,
    query_collection_ollama,
    embed_text_with_ollama,
    inventory_collection  
)

###############################################################################
# 1. Optional: Audio & Video ingestion placeholders
###############################################################################


###############################################################################
# 2. Set up "clients" for external LLMs or scoring
###############################################################################


from openai import OpenAI  # Replace with actual client if different

# Example scoring model client (Gemma)
scoring_model_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

# Example conversation model client (Llama NeMo)
conversation_model_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

###############################################################################
# 3. Initialize the RAG data (load conversation_data, IDAS, patient_data)
###############################################################################
initialize_ollama_rag_data()
###############################################################################
# 4. Initialize Chroma DB references for conversation history
###############################################################################
chroma_client = chromadb.Client(
    Settings(persist_directory="chroma_db_dir")
)
conversation_collection = chroma_client.get_or_create_collection(
    name="conversation_history",
    embedding_function=OllamaEmbeddingFunction(model_name="nomic-embed-text")
)

###############################################################################
# 5. Helper for storing & retrieving conversation
###############################################################################
def store_message_in_db(message_text: str, role: str, msg_id: str):
    if not isinstance(message_text, str):
        message_text = str(message_text)
    if not message_text.strip():
        return 
    embedding_fn = OllamaEmbeddingFunction(model_name="nomic-embed-text")
    embedding = embedding_fn([message_text])  # Pass as a list
    conversation_collection.add(
        documents=[message_text],
        metadatas=[{"role": role}],
        ids=[msg_id],
        embeddings=embedding  # Chroma expects a list of embeddings
    )

def get_relevant_conversation(k=20) -> str:
    """
    Retrieve top-k most relevant chunks from the conversation DB.
    """
    query = "Summarize the entire conversation."
    docs = query_collection_ollama(query, "conversation_data", k=k)
    return "\n".join(docs)

###############################################################################
# 6. Initialize the scoring data structures
###############################################################################
chat_responses = []
# Initialize will be handled dynamically in score_conversation

###############################################################################
# 7. System/greeting prompts (prompt-engineering)
###############################################################################
base_system_prompt = """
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
"""

greeting_prompt = """
[Internal Note: Do not include this note in your response.]

This is the first user message. Please respond with one short, warm, human greeting to welcome the user, encouraging them to share more.
No external help lines, no disclaimers, just a simple warm greeting.
"""

# Start the chat with a system-level instruction
chat_log = [{'role': 'system', 'content': base_system_prompt}]

###############################################################################
# 8. FastAPI & Jinja2 setup
###############################################################################
app = FastAPI()
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def chat_page(request: Request):
    return templates.TemplateResponse(
        "home.html",
        {"request": request, "chat_responses": chat_responses}
    )

###############################################################################
# 9. WebSocket endpoint: orchestrate RAG + scoring + conversation
###############################################################################
@app.websocket("/ws")
async def chat(websocket: WebSocket):
    await websocket.accept()

    global chat_responses, chat_log

    try:
        while True:
            # Receive text from the user
            user_input = await websocket.receive_text()
            chat_responses.append(user_input)

            # Store user message
            chat_log.append({'role': 'user', 'content': user_input})
            user_msg_id = f"user-{len(chat_responses)}"
            store_message_in_db(message_text=user_input, role="user", msg_id=user_msg_id)

            # Count user messages so far
            user_messages_count = sum(1 for m in chat_log if m['role'] == 'user')
            if user_messages_count == 1:
                # If first user message => respond with greeting
                chat_log.append({'role': 'system', 'content': greeting_prompt})
                response = conversation_model_client.chat.completions.create(
                    model="nvidia/llama-3.1-nemotron-70b-instruct",  # Replace with actual model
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
                continue

            # 1) Retrieve context from DB (the conversation_history)
            conversation_text = get_relevant_conversation(k=50)

            # 2) Score conversation (Gemma)
            ai_scores = score_conversation(conversation_text, scoring_model_client, inventory_collection)

            # Initialize or update scores
            if ai_scores:
                # Initialize item_to_symptoms
                item_to_symptoms = defaultdict(list)
                # Fetch inventory items
                inventory_items = fetch_inventory_items()
                for symptom, items in inventory_items.items():
                    for item in items:
                        item_to_symptoms[item].append(symptom)

                # Update scores and add new items to inventory
                item_scores, symptom_scores, max_symptom_scores = update_scores(
                    {},
                    {},
                    ai_scores,
                    [],  # REVERSE_KEYED_ITEMS if any
                    item_to_symptoms,
                    {}
                )

                # Collect explanations
                symptom_explanations = {symptom: [] for symptom in inventory_items.keys()}
                for entry in ai_scores:
                    s = entry['symptom']
                    explanation = entry.get('explanation', '')
                    score = entry['score']
                    it = entry['item']
                    symptom_explanations[s].append({
                        "item": it,
                        "score": score,
                        "explanation": explanation
                    })

            # 3) Check scoring completeness
            all_items_scored = all(val > 0 for val in item_scores.values())

            if not all_items_scored:
                # Some unscored items exist
                unscored_items = [itm for itm, val in item_scores.items() if val == 0]
                unscored_symptoms = set()
                for itm in unscored_items:
                    unscored_symptoms.update(item_to_symptoms.get(itm, []))

                if unscored_symptoms:
                    unscored_prompt = f"""
[Internal Note: Do not include this note in your response.]

You still need info about: {', '.join(unscored_symptoms)}.
Ask ONE very short open-ended question encouraging the user to share more.
"""
                    chat_log.append({'role': 'system', 'content': unscored_prompt})
            else:
                # Everything is scored => short warm end
                conclusion_prompt = """
[Internal Note: Do not include this note in your response.]

All items are now scored. Respond with ONE short warm acknowledgment only.
"""
                chat_log.append({'role': 'system', 'content': conclusion_prompt})

            # 4) Next assistant response
            response = conversation_model_client.chat.completions.create(
                model="nvidia/llama-3.1-nemotron-70b-instruct",  # Replace with actual model
                messages=chat_log,
                temperature=0.0,
                top_p=0.5,
                max_tokens=100,
                stream=True
            )

            ai_response = ''
            for chunk in response:
                content = chunk.choices[0].delta.get("content", "")
                if content:
                    ai_response += content
                    await websocket.send_text(content)

            chat_responses.append(ai_response)
            chat_log.append({'role': 'assistant', 'content': ai_response})

            # If all items are now scored, finalize
            if all_items_scored:
                total_score = sum(symptom_scores.values())
                if total_score > 0:
                    for s in symptom_scores:
                        symptom_scores[s] = (symptom_scores[s] / total_score) * 100
                else:
                    for s in symptom_scores:
                        symptom_scores[s] = 0

                # Save to JSON
                with open('symptom_scores.json', 'w') as f:
                    json.dump(symptom_scores, f, indent=4)

                symptom_details = {}
                for s in symptom_explanations:
                    symptom_details[s] = {
                        "score": symptom_scores[s],
                        "items": symptom_explanations[s]
                    }

                with open('symptom_details.json', 'w') as f:
                    json.dump(symptom_details, f, indent=4)

                # End conversation loop
                break

    except Exception as e:
        print("WebSocket error:", e)
        await websocket.close()

###############################################################################
# 10. Graph & Score endpoints
###############################################################################
@app.get("/graph", response_class=HTMLResponse)
async def graph(request: Request):
    return templates.TemplateResponse("graph.html", {"request": request})

@app.get("/graph_image")
async def graph_image():
    global symptom_scores
    try:
        with open('symptom_scores.json', 'r') as f:
            symptom_scores = json.load(f)
    except:
        symptom_scores = { "No Data": 0 }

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
