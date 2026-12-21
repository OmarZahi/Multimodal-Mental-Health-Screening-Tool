# Voice and text screening prototype

A FastAPI research prototype that explores how a conversation can be mapped to symptom scores. It accepts text or voice input, retrieves relevant inventory items, and draws a chart of the resulting scores.

**Use fictional examples only.** This prototype has no clinical validation or per-user isolation. Scores and audio can be written to shared local files. Keep it on a local machine. Never use it to make a diagnosis or a care decision.

## How it works

1. [FastAPI](app/main.py) accepts messages over WebSockets. In voice mode the server records from its own microphone and uses Deepgram for transcription.
2. [The retrieval layer](app/rag_pipeline.py) uses Ollama embeddings and Chroma to look up inventory text. The model endpoint receives conversation context.
3. [Scoring](app/standalone_scoring.py) maps the exchange to inventory items. The app exposes a chart and a score view. Voice mode uses ElevenLabs for playback.

## Local configuration

Use an isolated Python environment with the dependencies imported in the app modules, plus Uvicorn. Install Ollama locally and pull `nomic-embed-text`. The model and speech services require separate accounts and may incur charges.

Export the variable names in [app/.env.example](app/.env.example) in your shell or use a local secret manager. The Python modules read the process environment directly. Text mode requires `NVIDIA_API_KEY`. Voice mode also needs `DEEPGRAM_API_KEY` and `ELEVENLABS_API_KEY`.

From the repository root, after installing dependencies and configuring the environment, run the server locally.

```sh
cd app
python -m uvicorn main:app --host 127.0.0.1
```

Visit [the local app](http://127.0.0.1:8000). Optional conversation and demographic inputs are excluded from version control. Keep any local test fixtures synthetic.
