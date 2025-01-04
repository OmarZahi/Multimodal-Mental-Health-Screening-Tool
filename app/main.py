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

# RAG pipeline
from rag_pipeline import (
    initialize_ollama_rag_data,
    query_collection_ollama,
    embed_text_with_ollama,
    conversation_collection,
    inventory_collection,
    get_patient_demographics_text  # NEW helper
)

# Score logic
from score_main import (
    IDAS_SYMPTOM_DESCRIPTIONS,
    IDAS_SYMPTOM_ITEMS,
    initialize_scores,
    update_scores
)

# The advanced final scoring that sees entire conversation
from standalone_scoring import score_conversation_final as advanced_scoring

from openai import OpenAI

###############################################################################
# 1) Nemo client
###############################################################################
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

chat_responses = []
chat_log = []

# For scoring
item_scores = {}
symptom_scores = {}
symptom_explanations = defaultdict(list)

###############################################################################
# 3) Combine conversation + demographics
###############################################################################
def get_full_conversation_text() -> str:
    """
    Combine entire user + assistant messages with patient demographics text,
    so that the scoring model can factor in background info each time.
    """
    # 1) Gather the entire chat
    lines = []
    for entry in chat_log:
        role = entry["role"]
        content = entry["content"]
        if role == "user":
            lines.append(f"User: {content}")
        elif role == "assistant":
            lines.append(f"Assistant: {content}")
    chat_text = "\n".join(lines)

    # 2) Get the demographics from the patient_data collection
    demographics_text = get_patient_demographics_text()
    if demographics_text:
        # We'll just append it at the top or bottom. For clarity, let's do at the top:
        # You could also parse JSON if you want to selectively feed certain fields.
        # For now, we embed the entire text as "PATIENT DEMOGRAPHICS:"
        return f"PATIENT DEMOGRAPHICS:\n{demographics_text}\n\n{chat_text}"

    return chat_text

###############################################################################
# 4) Save/Load Scores
###############################################################################
def _save_scores(item_scores_dict, symptom_scores_dict, sym_expls):
    """
    Convert raw symptom_scores to 0..100 T-scores, store them in symptom_scores.json
    Also store item-level details in symptom_details.json
    """
    total_ = sum(symptom_scores_dict.values())
    if total_ > 0:
        for s in symptom_scores_dict:
            symptom_scores_dict[s] = (symptom_scores_dict[s]/total_)*100
    else:
        for s in symptom_scores_dict:
            symptom_scores_dict[s] = 0

    # symptom_scores.json => just the numeric T-scores per symptom
    with open("symptom_scores.json","w") as f:
        json.dump(symptom_scores_dict, f, indent=4)

    # symptom_details.json => T-score + item-level explanations
    detail_map = {}
    for s in sym_expls:
        detail_map[s] = {
            "score": symptom_scores_dict.get(s, 0),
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
# 5) Routes
###############################################################################
@app.get("/", response_class=HTMLResponse)
async def homepage(request: Request):
    return templates.TemplateResponse("home.html", {"request": request, "chat_responses": chat_responses})

@app.get("/graph", response_class=HTMLResponse)
async def graph(request: Request):
    return templates.TemplateResponse("graph.html", {"request": request})

@app.get("/graph_image")
async def graph_image():
    """
    Render a bar chart of T-scores from symptom_scores.json
    """
    try:
        with open("symptom_scores.json","r") as f:
            scs = json.load(f)
    except:
        scs = {"No Data":0}

    syms = list(scs.keys())
    vals = list(scs.values())

    color_bins = []
    for v in vals:
        sc = v if isinstance(v,(int,float)) else 0
        if sc < 20:
            color_bins.append("#d4f7d0") # minimal
        elif sc < 40:
            color_bins.append("#a0f7c2") # mild
        elif sc < 60:
            color_bins.append("#ffdd94") # moderate
        elif sc < 80:
            color_bins.append("#ffb694") # severe
        else:
            color_bins.append("#ff6e6e") # very severe

    plt.figure(figsize=(12,6))
    plt.bar(syms, vals, color=color_bins)
    plt.xticks(rotation=90)
    plt.xlabel("Symptoms")
    plt.ylabel("Scores (0-100)")
    plt.title("T-Scores\n0-19=Min,20-39=Mild,40-59=Mod,60-79=Sev,80-100=VS")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close()
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")

@app.get("/current_scores")
async def current_scores():
    """
    Returns the full details from symptom_details.json
    including T-scores + item-level data
    """
    try:
        with open("symptom_details.json","r") as f:
            details = json.load(f)
        return JSONResponse(content=details)
    except:
        return JSONResponse(content={"error":"No details available"}, status_code=404)

###############################################################################
# 6) WebSocket Chat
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

            if not chat_log:
                instructions = """
You are a mental health screening assistant in a psychological clinic.
Respond with EXACTLY ONE short open-ended question or reflection each time.
No disclaimers, no internal or scoring text. Just a gentle, single-sentence approach.
""".strip()

                greeting = """
[Internal Note: do not show me in the output]
Open with a short greeting that invites the user to describe their feelings or symptoms more.
""".strip()

                first_msg = f"{instructions}\n\n{greeting}\n\nUser says: {user_msg}"
                chat_log.append({"role": "user", "content": first_msg})
            else:
                chat_log.append({"role": "user", "content": user_msg})

            # 1) Nemo conversation: streaming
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
                # Guard against None
                safe_chunk = chunk if chunk else ""
                # Filter out lines containing certain internal text
                filtered_chunk = (safe_chunk).replace("Scoring (Internal Tracking)","") \
                                             .replace("internal tracking","") \
                                             .replace("risk","")
                ai_reply += filtered_chunk
                await websocket.send_text(filtered_chunk)

            chat_log.append({"role":"assistant","content": ai_reply})
            chat_responses.append(ai_reply)

            # 2) SCORING with entire conversation + demographics
            full_conv_text = get_full_conversation_text()
            ai_scores = advanced_scoring(full_conv_text)
            print("\n[Chat] Nemo Scores =>", ai_scores)

            if ai_scores:
                # If not init
                if not item_scores and not symptom_scores:
                    base_items = IDAS_SYMPTOM_ITEMS()
                    item_scores, symptom_scores = initialize_scores(base_items)

                # Build item->sym map from IDAS
                base_items = IDAS_SYMPTOM_ITEMS()
                item_to_sym = defaultdict(list)
                for sym, items_list in base_items.items():
                    for it_ in items_list:
                        item_to_sym[it_].append(sym)

                # Convert 0..100 => item-level 1..5
                updated_entries = []
                for sym_obj in ai_scores:
                    symptom_name = sym_obj["symptom"]
                    s_score_0_100 = sym_obj["score"]
                    scaled_item_score = max(1, min(5, 1 + s_score_0_100 // 20))
                    for sub_item in sym_obj["items"]:
                        updated_entries.append({
                            "symptom": symptom_name,
                            "item": sub_item["item"],
                            "score": scaled_item_score,
                            "explanation": sub_item["explanation"]
                        })

                reverse_keyed_items = []
                item_scores, symptom_scores = update_scores(
                    item_scores,
                    symptom_scores,
                    updated_entries,
                    reverse_keyed_items,
                    item_to_sym
                )

                # Build top-level explanations
                for sym_dict in ai_scores:
                    s_ = sym_dict["symptom"]
                    sc_ = sym_dict["score"]
                    ex_ = sym_dict["explanation"]
                    # We'll store each symptom's data for the front-end
                    symptom_explanations[s_].append({
                        "score": sc_,
                        "explanation": ex_,
                        "items": sym_dict["items"]
                    })

                _save_scores(item_scores, symptom_scores, symptom_explanations)
            else:
                if not os.path.exists("symptom_scores.json"):
                    _write_empty_scores()

    except Exception as e:
        print("[ERROR] WebSocket =>", e)
        await websocket.close()

async def stream_chunks(resp):
    for chunk in resp:
        if chunk and chunk.choices and len(chunk.choices) > 0:
            delta = chunk.choices[0].delta
            content = delta.content if delta else ""
            yield content
        else:
            yield ""
