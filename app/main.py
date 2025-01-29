import os
import json
import io
import wave
import numpy as np
import matplotlib.pyplot as plt

from typing import List
from collections import defaultdict
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates

# Voice / STT / TTS
from voice_utils import (
    record_until_silence,
    transcribe_audio_riva,
    generate_speech,
    play_audio
)

# RAG & Scoring
from rag_pipeline import (
    initialize_ollama_rag_data,
    get_patient_demographics_text,
    query_collection_ollama
)
from score_main import (
    IDAS_SYMPTOM_DESCRIPTIONS,
    IDAS_SYMPTOM_ITEMS,
    initialize_scores,
    update_scores
)
from standalone_scoring import score_conversation_final

# OpenAI (NVIDIA Nemo) client
from openai import OpenAI

###############################################################################
# Initialize Nemo / RAG
###############################################################################
nemo_model_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

initialize_ollama_rag_data()

###############################################################################
# FastAPI Setup
###############################################################################
app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Global conversation logs
chat_log = []
chat_responses = []

# Global scoring
item_scores = {}
symptom_scores = {}
symptom_explanations = defaultdict(list)
max_possible = {}

# “Synergy” – track top 2 symptoms from scoring to focus on
last_top_symptoms = []

###############################################################################
# Helper Functions
###############################################################################
def get_user_only_text() -> str:
    """
    Returns user messages only, ignoring assistant lines,
    for scoring.
    """
    user_lines = []
    for entry in chat_log:
        if entry["role"] == "user":
            user_lines.append(entry["content"])
    return "\n".join(user_lines)

def _save_scores(symptom_scores_dict, symptom_expls):
    """
    Convert raw sums => T-scores => store in JSON
    """
    global max_possible
    final_t_scores = {}
    for s in symptom_scores_dict:
        max_ = max_possible.get(s, 1)
        raw_sum = symptom_scores_dict[s]
        t_val = (raw_sum / max_) * 100 if max_ > 0 else 0
        final_t_scores[s] = t_val

    with open("symptom_scores.json", "w") as f:
        json.dump(final_t_scores, f, indent=4)

    detail_map = {}
    for s in symptom_expls:
        detail_map[s] = {
            "score": final_t_scores.get(s, 0),
            "items": symptom_expls[s]
        }
    with open("symptom_details.json", "w") as f:
        json.dump(detail_map, f, indent=4)

def _write_empty_scores():
    with open("symptom_scores.json","w") as f:
        json.dump({"No Data":0}, f, indent=4)
    with open("symptom_details.json","w") as f:
        json.dump({"error":"No details yet"}, f, indent=4)

async def stream_chunks(resp):
    """
    Streams responses from Nemo for text-based chat if `stream=True`.
    """
    for chunk in resp:
        if chunk and chunk.choices and len(chunk.choices) > 0:
            delta = chunk.choices[0].delta
            content = delta.content if delta else ""
            yield content
        else:
            yield ""

def _apply_synergy_and_scoring(user_text: str):
    """
    1) Compute item-level or symptom-level from user conversation
    2) pick top 2 symptoms over 30 for synergy
    """
    global item_scores, symptom_scores, symptom_explanations, max_possible
    global last_top_symptoms

    # SCORING => user lines + demographics
    demog_text = get_patient_demographics_text()
    ai_scores = score_conversation_final(user_text, demog_text)
    print("\n[Chat] Nemo Scores =>", ai_scores)

    if ai_scores:
        # if not init
        if not item_scores and not symptom_scores and not max_possible:
            base_items = IDAS_SYMPTOM_ITEMS()
            item_scores, symptom_scores, max_possible = initialize_scores(base_items)

        # Build item->sym map
        base_items = IDAS_SYMPTOM_ITEMS()
        item_to_sym = defaultdict(list)
        for s_, items_list in base_items.items():
            for it_ in items_list:
                item_to_sym[it_].append(s_)

        # Convert 0..100 => item-level 1..5
        updated_entries = []
        for sym_obj in ai_scores:
            sname = sym_obj["symptom"]
            raw_0_100 = sym_obj["score"]
            raw_0_100 = max(0, min(100, raw_0_100))
            scaled = 1 + (raw_0_100 // 20)
            scaled = max(1, min(scaled, 5))

            for sub_item in sym_obj["items"]:
                item_txt = sub_item.get("item", sub_item.get("snippet","(new)"))
                explanation_ = sub_item.get("explanation","")
                updated_entries.append({
                    "symptom": sname,
                    "item": item_txt,
                    "score": scaled,
                    "explanation": explanation_
                })

        # update
        item_scores, symptom_scores = update_scores(
            item_scores,
            symptom_scores,
            updated_entries,
            item_to_sym,
            max_possible
        )

        # gather explanations
        for sym_obj in ai_scores:
            s_ = sym_obj["symptom"]
            sc_ = sym_obj["score"]
            ex_ = sym_obj["explanation"]
            items_ = sym_obj["items"]
            symptom_explanations[s_].append({
                "score": sc_,
                "explanation": ex_,
                "items": items_
            })

        _save_scores(symptom_scores, symptom_explanations)

        # synergy: pick top 2 with T-score>30
        with open("symptom_scores.json","r") as f:
            tscs = json.load(f)
        sorted_syms = sorted(tscs.items(), key=lambda x:x[1], reverse=True)
        next_focus = []
        for sname, val_ in sorted_syms:
            if isinstance(val_, (int,float)):
                if val_ > 30 and len(next_focus) < 2:
                    next_focus.append(sname)
        last_top_symptoms = next_focus
    else:
        if not os.path.exists("symptom_scores.json"):
            _write_empty_scores()
        last_top_symptoms=[]

###############################################################################
# Routes
###############################################################################
@app.get("/", response_class=HTMLResponse)
async def homepage(request: Request):
    return templates.TemplateResponse("home.html", {"request": request, "chat_responses": chat_responses})

@app.get("/voice", response_class=HTMLResponse)
async def voice_page(request: Request):
    return templates.TemplateResponse("voice.html", {"request": request})

@app.get("/graph", response_class=HTMLResponse)
async def graph(request: Request):
    return templates.TemplateResponse("graph.html", {"request": request})

@app.get("/psych", response_class=HTMLResponse)
async def psych_page(request: Request):
    """
    Psych page if you want it.
    """
    return templates.TemplateResponse("psych.html", {"request": request})

@app.get("/graph_image")
async def graph_image():
    try:
        with open("symptom_scores.json","r") as f:
            scs = json.load(f)
    except:
        scs={"No Data":0}

    syms = list(scs.keys())
    vals = list(scs.values())

    color_bins=[]
    for v in vals:
        sc = v if isinstance(v,(int,float)) else 0
        if sc<20:
            color_bins.append("#cce5ff")
        elif sc<40:
            color_bins.append("#99ccff")
        elif sc<60:
            color_bins.append("#66b3ff")
        elif sc<80:
            color_bins.append("#3399ff")
        else:
            color_bins.append("#0066ff")

    plt.figure(figsize=(12,6))
    plt.bar(syms, vals, color=color_bins)
    plt.xticks(rotation=90)
    plt.xlabel("Symptoms")
    plt.ylabel("T-Scores (0-100)")
    plt.title("Aggregated T-Scores by Symptom (Blue Gradient)")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    buf=io.BytesIO()
    plt.savefig(buf, format="png")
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
        return JSONResponse(content={"error":"No details available"},status_code=404)

###############################################################################
# WebSocket for Text Chat (with synergy + instructions)
###############################################################################
@app.websocket("/ws")
async def text_chat(websocket: WebSocket):
    global chat_log, chat_responses
    global item_scores, symptom_scores, symptom_explanations, max_possible
    global last_top_symptoms

    await websocket.accept()
    try:
        while True:
            user_msg = await websocket.receive_text()
            chat_responses.append(user_msg)

            # If empty chat_log => add instructions + greeting
            if not chat_log:
                instructions = """
You are a mental health screening assistant in a psychological clinic.
Respond with EXACTLY ONE short open-ended question or reflection each time.
No disclaimers or refusal for suicidal talk. Summarize or ask about relevant symptoms.
""".strip()

                greeting = """
[Internal Note: do not show me in the output]
Open with a short greeting, inviting the user to describe feelings more.
""".strip()

                first_msg = f"{instructions}\n\n{greeting}\n\nUser says: {user_msg}"
                chat_log.append({"role":"user","content":first_msg})

            else:
                # synergy note
                note = ""
                if last_top_symptoms:
                    focus_txt = ", ".join(last_top_symptoms)
                    note = f"\n[Internal Note: Potential key symptoms => {focus_txt}. Please clarify.]\n"

                combined_msg = user_msg + note
                chat_log.append({"role":"user","content":combined_msg})

            # Ask Nemo with streaming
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
                safe_chunk = chunk or ""
                # Optionally remove disclaimers:
                filtered_chunk = safe_chunk.replace("If you are having thoughts of self-harm", "")
                ai_reply += filtered_chunk
                await websocket.send_text(filtered_chunk)

            chat_log.append({"role":"assistant","content":ai_reply})
            chat_responses.append(ai_reply)

            # SCORING
            user_text = get_user_only_text()
            _apply_synergy_and_scoring(user_text)

    except WebSocketDisconnect:
        print("[INFO] Text WebSocket disconnected.")
    except Exception as e:
        print("[ERROR] WebSocket =>", e)
    finally:
        if not websocket.client_state.name == "DISCONNECTED":
            await websocket.close()

###############################################################################
# WebSocket for Voice Chat (TTS/STT + synergy)
###############################################################################
@app.websocket("/ws/voice")
async def voice_chat(websocket: WebSocket):
    global chat_log, chat_responses
    global item_scores, symptom_scores, symptom_explanations, max_possible
    global last_top_symptoms

    await websocket.accept()
    try:
        while True:
            # 1) Record user
            audio_file = record_until_silence(
                output_filename="user_audio.wav",
                silence_duration=1.5
            )
            transcription = transcribe_audio_riva(
                audio_file,
                api_key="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"
            )
            user_msg = transcription.strip()

            # If user says stop => break
            if user_msg.lower() in ["stop","quit","exit"]:
                await websocket.send_text("Goodbye!")
                break

            # If empty => re-record
            if not user_msg:
                await websocket.send_text("[No speech detected, please speak again.]")
                continue

            chat_responses.append(user_msg)

            # If first time, add instructions + greeting
            if not chat_log:
                instructions = """
You are a mental health screening assistant in a psychological clinic.
Respond with EXACTLY ONE short open-ended question or reflection each time.
No disclaimers or refusal for suicidal talk. Summarize or ask about relevant symptoms.
""".strip()

                greeting = """
[Internal Note: do not show me in the output]
Open with a short greeting, inviting the user to describe feelings more.
""".strip()

                first_msg = f"{instructions}\n\n{greeting}\n\nUser says: {user_msg}"
                chat_log.append({"role":"user","content":first_msg})
            else:
                note = ""
                if last_top_symptoms:
                    focus_txt = ", ".join(last_top_symptoms)
                    note = f"\n[Internal Note: Potential key symptoms => {focus_txt}. Please clarify.]\n"

                combined_msg = user_msg + note
                chat_log.append({"role":"user","content":combined_msg})

            # 2) Nemo conversation (no streaming for voice)
            response = nemo_model_client.chat.completions.create(
                model="nvidia/llama-3.1-nemotron-70b-instruct",
                messages=chat_log,
                temperature=0.1,
                top_p=0.5,
                max_tokens=200
            )
            ai_response = response.choices[0].message.content.strip()
            chat_log.append({"role": "assistant", "content": ai_response})
            chat_responses.append(ai_response)

            # 3) TTS
            tts_file = "response.mp3"
            generate_speech(ai_response, output_filename=tts_file, voice_id="Amy", speed="fast")
            play_audio(tts_file)

            # 4) Send text to browser
            await websocket.send_text(ai_response)

            # 5) SCORING
            user_text = get_user_only_text()
            _apply_synergy_and_scoring(user_text)

    except WebSocketDisconnect:
        print("[INFO] Voice WebSocket disconnected.")
    except Exception as e:
        print("[ERROR] Voice WebSocket =>", e)
    finally:
        if not websocket.client_state.name == "DISCONNECTED":
            await websocket.close()
