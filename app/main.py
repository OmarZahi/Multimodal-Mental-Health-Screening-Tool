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

# RAG
from rag_pipeline import (
    initialize_ollama_rag_data,
    query_collection_ollama,
    embed_text_with_ollama,
    conversation_collection,
    inventory_collection
)
# scoring
from score_main import (
    score_conversation_final,
    update_scores,
    fetch_inventory_items,
    initialize_scores
)

from openai import OpenAI

###############################################################################
# 1) Nemo client
###############################################################################
# Using one Nemo model for both conversation & scoring behind the scenes
nemo_model_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

###############################################################################
# 2) Initialize RAG
###############################################################################
initialize_ollama_rag_data()

app = FastAPI()
templates = Jinja2Templates(directory="templates")

###############################################################################
# 3) Globals
###############################################################################
chat_responses = []
chat_log = []

item_scores = {}
symptom_scores = {}
symptom_explanations = defaultdict(list)

###############################################################################
# 4) Helpers
###############################################################################
def store_message_in_db(text:str, role:str, msg_id:str):
    if not text.strip():
        return
    emb = embed_text_with_ollama(text)
    conversation_collection.add(
        documents=[text],
        metadatas=[{"role":role}],
        ids=[msg_id],
        embeddings=[emb]
    )

def get_relevant_conversation(k=9)->str:
    docs = query_collection_ollama("Summarize the entire conversation.", "conversation_data", k=k)
    return "\n".join(docs)

###############################################################################
# 5) Nemo instructions
###############################################################################
nemo_instructions = """
You are Nemo, a mental health screening assistant in a psychological clinic.
Respond with EXACTLY ONE short open-ended question or reflection each time.
No disclaimers, no internal or scoring text. Just a gentle, single-sentence approach.
""".strip()

nemo_greeting = """
[Internal Note: do not show me in the output]

Open with a short greeting that invites the user to describe their feelings or symptoms more.
""".strip()

@app.get("/", response_class=HTMLResponse)
async def homepage(request: Request):
    return templates.TemplateResponse("home.html", {"request": request, "chat_responses": chat_responses})

###############################################################################
# 6) WebSocket
###############################################################################
@app.websocket("/ws")
async def chat(websocket: WebSocket):
    await websocket.accept()

    global chat_responses, chat_log
    global item_scores, symptom_scores, symptom_explanations

    try:
        while True:
            user_msg = await websocket.receive_text()
            chat_responses.append(user_msg)
            msg_id = f"user-{len(chat_responses)}"

            if not chat_log:
                first_msg = f"{nemo_instructions}\n\n{nemo_greeting}\n\nUser says: {user_msg}"
                chat_log.append({"role":"user","content": first_msg})
                store_message_in_db(first_msg, "user", msg_id)
            else:
                chat_log.append({"role":"user","content":user_msg})
                store_message_in_db(user_msg, "user", msg_id)

            # Nemo conversation
            response = nemo_model_client.chat.completions.create(
                model="nvidia/llama-3.1-nemotron-70b-instruct",
                messages=chat_log,
                temperature=0.1,
                top_p=0.5,
                max_tokens=100,
                stream=True
            )
            ai_reply = ""
            async for chunk in stream_chunks(response):
                # Filter out lines containing "Scoring (Internal Tracking)" or "internal" or "risk"
                filtered_chunk = chunk
                if "Scoring (Internal Tracking)" in filtered_chunk or "internal tracking" in filtered_chunk:
                    filtered_chunk = filtered_chunk.replace("Scoring (Internal Tracking)","") \
                                                 .replace("internal tracking","")
                ai_reply += filtered_chunk
                await websocket.send_text(filtered_chunk)

            chat_responses.append(ai_reply)
            chat_log.append({"role":"assistant","content":ai_reply})

            # now do scoring
            entire_conv = get_relevant_conversation()
            ai_scores = score_conversation_final(entire_conv, nemo_model_client, inventory_collection)
            print("[Chat] Nemo Scores =>", ai_scores)

            if ai_scores and len(ai_scores)>0:
                # init if needed
                if not item_scores and not symptom_scores:
                    inv_items = fetch_inventory_items()
                    item_scores, symptom_scores = initialize_scores(inv_items)

                # Build item->sym map
                inv_items = fetch_inventory_items()
                item_to_sym = defaultdict(list)
                for s, its in inv_items.items():
                    for it in its:
                        item_to_sym[it].append(s)

                item_scores, symptom_scores = update_scores(
                    item_scores, symptom_scores, ai_scores,
                    reverse_keyed_items=[],
                    item_to_symptoms=item_to_sym
                )
                # gather explanations
                for entry in ai_scores:
                    s_ = entry["symptom"]
                    it_ = entry["item"]
                    sc_ = entry["score"]
                    ex_ = entry["explanation"]
                    symptom_explanations[s_].append({"item":it_,"score":sc_,"explanation":ex_})

                _save_scores(item_scores, symptom_scores, symptom_explanations)
            else:
                # write empty if not present
                if not os.path.exists("symptom_scores.json"):
                    _write_empty_scores()

    except Exception as e:
        print("[ERROR] WebSocket =>", e)
        await websocket.close()

async def stream_chunks(resp):
    for chunk in resp:
        c = chunk.choices[0].delta.content
        yield c

def _save_scores(item_scores_dict, symptom_scores_dict, sym_expls):
    total_ = sum(symptom_scores_dict.values())
    if total_>0:
        for s in symptom_scores_dict:
            symptom_scores_dict[s] = (symptom_scores_dict[s]/total_)*100
    else:
        for s in symptom_scores_dict:
            symptom_scores_dict[s]=0

    with open("symptom_scores.json","w") as f:
        json.dump(symptom_scores_dict, f, indent=4)

    detail_map={}
    for s in sym_expls:
        detail_map[s] = {
            "score": symptom_scores_dict.get(s,0),
            "items": sym_expls[s]
        }
    with open("symptom_details.json","w") as f:
        json.dump(detail_map, f, indent=4)

def _write_empty_scores():
    with open("symptom_scores.json","w") as f:
        json.dump({"No Data":0}, f, indent=4)
    with open("symptom_details.json","w") as f:
        json.dump({"error":"No details yet"}, f, indent=4)

###############################################################################
# 7) Graph Endpoints
###############################################################################
@app.get("/graph", response_class=HTMLResponse)
async def graph(request: Request):
    return templates.TemplateResponse("graph.html", {"request": request})

@app.get("/graph_image")
async def graph_image():
    try:
        with open("symptom_scores.json","r") as f:
            scs = json.load(f)
    except:
        scs={"No Data":0}

    syms=list(scs.keys())
    vals=list(scs.values())

    color_bins=[]
    for v in vals:
        sc= v if isinstance(v,(int,float)) else 0
        if sc<20:
            color_bins.append("#d4f7d0") # minimal
        elif sc<40:
            color_bins.append("#a0f7c2") # mild
        elif sc<60:
            color_bins.append("#ffdd94") # moderate
        elif sc<80:
            color_bins.append("#ffb694") # severe
        else:
            color_bins.append("#ff6e6e") # very severe

    plt.figure(figsize=(12,6))
    plt.bar(syms,vals,color=color_bins)
    plt.xticks(rotation=90)
    plt.xlabel("Symptoms")
    plt.ylabel("Scores (0-100)")
    plt.title("T-Score\n0-19=Min,20-39=Mild,40-59=Mod,60-79=Sev,80-100=VS")
    plt.grid(axis='y',linestyle='--',alpha=0.7)
    plt.tight_layout()

    buf=io.BytesIO()
    plt.savefig(buf,format="png")
    plt.close()
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")

@app.get("/current_scores")
async def current_scores():
    try:
        with open("symptom_details.json","r") as f:
            details=json.load(f)
        return JSONResponse(content=details)
    except:
        return JSONResponse(content={"error":"No details available"}, status_code=404)
