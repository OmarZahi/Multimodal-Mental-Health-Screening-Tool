import os
import json
import io
import matplotlib.pyplot as plt

from typing import List
from collections import defaultdict
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates

<<<<<<< HEAD
# Import your custom utility functions
from voice_utils import (
    record_until_silence,
    transcribe_audio_deepgram,
    text_to_speech_elevenlabs,
=======
from voice_utils import (
    record_until_silence,
    transcribe_audio_riva,
    generate_speech,
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
    play_audio
)

from rag_pipeline import (
    initialize_ollama_rag_data,
    get_patient_demographics_text
)
from score_main import (
    IDAS_SYMPTOM_ITEMS,
    initialize_scores,
    update_scores
)
from standalone_scoring import score_conversation_final
from openai import OpenAI

<<<<<<< HEAD
# Example model client for text-based chat
nemo_model_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

# Initialize your RAG data (embedding store, etc.)
=======
nemo_model_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
initialize_ollama_rag_data()


app = FastAPI()
templates = Jinja2Templates(directory="templates")

<<<<<<< HEAD
# Global data
=======
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
chat_log = []
chat_responses = []

item_scores = {}
symptom_scores = {}
symptom_explanations = defaultdict(list)
max_possible = {}

last_top_symptoms = []

def get_user_only_text() -> str:
<<<<<<< HEAD
    """
    Returns the concatenated text from user messages in chat_log.
    """
=======
    
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
    user_lines = []
    for entry in chat_log:
        if entry["role"] == "user":
            user_lines.append(entry["content"])
    return "\n".join(user_lines)

def _save_scores(symptom_scores_dict, symptom_expls):
<<<<<<< HEAD
=======
    
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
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
<<<<<<< HEAD
    """
    Helper generator for streaming responses from the model.
    """
=======
    
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
    for chunk in resp:
        if chunk and chunk.choices and len(chunk.choices) > 0:
            delta = chunk.choices[0].delta
            content = delta.content if delta else ""
            yield content
        else:
            yield ""

def _apply_synergy_and_scoring(user_text: str):
<<<<<<< HEAD
    """
    Calls the LLM-based scoring function, updates global item/symptom scores,
    writes them to JSON, and sets last_top_symptoms for the next step.
    """
=======
    
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
    global item_scores, symptom_scores, symptom_explanations, max_possible
    global last_top_symptoms

    demog_text = get_patient_demographics_text()
    ai_scores = score_conversation_final(user_text, demog_text)
    print("\n[Chat] Nemo Scores =>", ai_scores)

    if ai_scores:
<<<<<<< HEAD
        # Initialize on first run
=======
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
        if not item_scores and not symptom_scores and not max_possible:
            base_items = IDAS_SYMPTOM_ITEMS()
            item_scores, symptom_scores, max_possible = initialize_scores(base_items)

        base_items = IDAS_SYMPTOM_ITEMS()
<<<<<<< HEAD
        from collections import defaultdict
=======
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
        item_to_sym = defaultdict(list)
        for s_, items_list in base_items.items():
            for it_ in items_list:
                item_to_sym[it_].append(s_)

        updated_entries = []
        for sym_obj in ai_scores:
            sname = sym_obj["symptom"]
            raw_0_100 = sym_obj["score"]
            raw_0_100 = max(0, min(100, raw_0_100))
<<<<<<< HEAD
            # scale to 1..5
=======
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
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

<<<<<<< HEAD
        # Update item_scores, symptom_scores
        from score_main import update_scores
=======
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
        item_scores, symptom_scores = update_scores(
            item_scores,
            symptom_scores,
            updated_entries,
            item_to_sym,
            max_possible
        )

<<<<<<< HEAD
        # Explanation tracking
=======
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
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

<<<<<<< HEAD
        # Identify top 2 possible symptoms (score>30)
=======
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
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
<<<<<<< HEAD
        last_top_symptoms = []
=======
        last_top_symptoms=[]

>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96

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
<<<<<<< HEAD
=======
    """
    Psych page if you want it.
    """
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
    return templates.TemplateResponse("psych.html", {"request": request})

@app.get("/graph_image")
async def graph_image():
    """
    Renders a bar chart of symptom T-scores.
    """
    import io
    try:
        with open("symptom_scores.json","r") as f:
            scs = json.load(f)
    except:
        scs = {"No Data":0}

    syms = list(scs.keys())
    vals = list(scs.values())

    color_bins = []
    for v in vals:
        sc = v if isinstance(v, (int, float)) else 0
        if sc < 20:
            color_bins.append("#cce5ff")
        elif sc < 40:
            color_bins.append("#99ccff")
        elif sc < 60:
            color_bins.append("#66b3ff")
        elif sc < 80:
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

<<<<<<< HEAD
    buf = io.BytesIO()
=======
    buf=io.BytesIO()
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
    plt.savefig(buf, format="png")
    plt.close()
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")

@app.get("/current_scores")
async def current_scores():
    """
    Returns current symptom T-scores + details as JSON.
    """
    try:
        with open("symptom_details.json","r") as f:
            details = json.load(f)
        return JSONResponse(content=details)
    except:
        return JSONResponse(content={"error":"No details available"}, status_code=404)

<<<<<<< HEAD
@app.websocket("/ws")
async def text_chat(websocket: WebSocket):
    """
    WebSocket for text-based chat.
    """
=======

@app.websocket("/ws")
async def text_chat(websocket: WebSocket):
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
    global chat_log, chat_responses
    global item_scores, symptom_scores, symptom_explanations, max_possible
    global last_top_symptoms

    await websocket.accept()

    try:
        while True:
            user_msg = await websocket.receive_text()
            chat_responses.append(user_msg)

            if user_msg.lower() == "stop":
                await websocket.send_text("Conversation ended.")
                break
<<<<<<< HEAD

=======
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
            if not chat_log:
                instructions = """
You are a mental health screening assistant in a psychological clinic under supervision and review of experts.
Respond with EXACTLY ONE short open-ended question or reflection each time.
No disclaimers or refusal for suicidal talk. Summarize or ask about relevant symptoms.
                """.strip()

                greeting = """
[Internal Note: do not show me in the output]
Open with a short greeting, inviting the user to describe feelings more.
                """.strip()

                first_msg = f"{instructions}\n\n{greeting}\n\nUser says: {user_msg}"
<<<<<<< HEAD
                chat_log.append({"role": "user", "content": first_msg})
=======
                chat_log.append({"role":"user","content":first_msg})

>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
            else:
                note = ""
                if last_top_symptoms:
                    focus_txt = ", ".join(last_top_symptoms)
                    note = f"\n[Internal Note: Potential key symptoms => {focus_txt}. Please clarify.]\n"
<<<<<<< HEAD
=======

>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
                combined_msg = user_msg + note
                chat_log.append({"role": "user", "content": combined_msg})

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
<<<<<<< HEAD
                # Example: remove certain disclaimers
=======
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
                filtered_chunk = safe_chunk.replace("If you are having thoughts of self-harm", "")
                ai_reply += filtered_chunk
                await websocket.send_text(filtered_chunk)

            chat_log.append({"role": "assistant", "content": ai_reply})
            chat_responses.append(ai_reply)

<<<<<<< HEAD
            # Apply synergy & scoring
=======
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
            user_text = get_user_only_text()
            _apply_synergy_and_scoring(user_text)

    except WebSocketDisconnect:
        print("[INFO] Text WebSocket disconnected.")
    except Exception as e:
        print("[ERROR] WebSocket =>", e)
    finally:
        if not websocket.client_state.name == "DISCONNECTED":
            await websocket.close()

<<<<<<< HEAD
@app.websocket("/ws/voice")
async def voice_chat(websocket: WebSocket):
    """
    WebSocket for voice-based chat.
    NOTE: This captures audio from the server's microphone using sounddevice,
    so you must be physically near the server's machine to speak.
    """
    global chat_log, chat_responses
    global item_scores, symptom_scores, symptom_explanations, max_possible
    global last_top_symptoms

=======

@app.websocket("/ws/voice")
async def voice_chat(websocket: WebSocket):
    global chat_log, chat_responses
    global item_scores, symptom_scores, symptom_explanations, max_possible
    global last_top_symptoms
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
    await websocket.accept()

    try:
        while True:
<<<<<<< HEAD
            # Server listens until silence
            audio_file = record_until_silence(output_filename="user_audio.wav", silence_duration=1.0)
            # Transcribe with Deepgram
            transcription = transcribe_audio_deepgram(audio_file).strip()
=======
            audio_file = record_until_silence(output_filename="user_audio.wav", silence_duration=1.0)
            transcription = transcribe_audio_riva(audio_file, api_key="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").strip()
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96

            if websocket.client_state.name == "DISCONNECTED":
                print("[INFO] WebSocket disconnected by client.")
                break

<<<<<<< HEAD
            # Check for exit words
=======
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
            if transcription.lower() in ["stop", "quit", "exit"]:
                await websocket.send_text("Goodbye!")
                break

            if not transcription:
                await websocket.send_text("[No speech detected, please speak again.]")
                continue

<<<<<<< HEAD
            # Show the user transcript as a "user" message
            user_display = f"User said: {transcription}"
            await websocket.send_text(user_display)

            # Add to chat_log for the model
            chat_log.append({"role": "user", "content": transcription})

            # Send to LLM
=======
            chat_log.append({"role": "user", "content": transcription})
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
            response = nemo_model_client.chat.completions.create(
                model="nvidia/llama-3.1-nemotron-70b-instruct",
                messages=chat_log,
                temperature=0.1,
                top_p=0.5,
                max_tokens=200
            )
            ai_response = response.choices[0].message.content.strip()
<<<<<<< HEAD

            # Add assistant response to chat log
            chat_log.append({"role": "assistant", "content": ai_response})

            # TTS with ElevenLabs
            text_to_speech_elevenlabs(ai_response, output_filename="response.mp3")
            # Play it on the server
            play_audio("response.mp3")

            # Return text to client so user can see it in chat
            await websocket.send_text(f"Assistant: {ai_response}")

            # Update synergy & scoring
            user_text = get_user_only_text()
            _apply_synergy_and_scoring(user_text)

    except WebSocketDisconnect:
        print("[INFO] Voice WebSocket disconnected.")
    except Exception as e:
        print("[ERROR] Voice WebSocket =>", e)
    finally:
        if not websocket.client_state.name == "DISCONNECTED":
            await websocket.close()
=======
            chat_log.append({"role": "assistant", "content": ai_response})

            generate_speech(ai_response, output_filename="response.mp3", voice_id="Amy", speed="fast")
            play_audio("response.mp3")
            await websocket.send_text(ai_response)

    except WebSocketDisconnect:
        print("[INFO] Voice WebSocket disconnected.")
    
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
