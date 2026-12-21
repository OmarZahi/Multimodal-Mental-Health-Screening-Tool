import os
import requests
import sounddevice as sd
import numpy as np
import wave
from playsound import playsound
import time

# Replace with your actual ElevenLabs API key and desired Voice ID
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
VOICE_ID = "iCrDUkL56s3C8sCRl7wb"

# Replace with your actual Deepgram API key
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")

def text_to_speech_elevenlabs(text, output_filename="response.mp3"):
    if not ELEVENLABS_API_KEY:
        raise RuntimeError("Set ELEVENLABS_API_KEY to use voice mode.")
    """
    Generate TTS via ElevenLabs and save to an MP3 file.
    """
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}/stream"
    headers = {
        "xi-api-key": ELEVENLABS_API_KEY,
        "Content-Type": "application/json"
    }
    data = {
        "text": text,
        "model_id": "eleven_monolingual_v1",
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.8}
    }
    response = requests.post(url, headers=headers, json=data, stream=True)
    if response.status_code == 200:
        with open(output_filename, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024):
                if chunk:
                    f.write(chunk)
        print(f"✅ TTS saved as {output_filename}")
    else:
        print("❌ TTS failed:", response.text)

def play_audio(filename):
    """
    Play the given audio file (MP3/WAV) on the server machine.
    """
    playsound(filename)

def record_until_silence(output_filename="user_audio.wav", silence_duration=1.0, threshold=500, fs=16000, max_duration=5.0):
    """
    Continuously record from the server's microphone until either:
      - 'silence_duration' seconds of low audio level are detected, or
      - a maximum duration of 'max_duration' seconds is reached.
    Then save the recording to a WAV file.
    """
    print("Recording... Speak now.")
    rec_data = []
    silent_chunks = 0
    chunk_duration = 0.5  # seconds per chunk
    chunk_samples = int(fs * chunk_duration)
    start_time = time.time()

    stream = sd.InputStream(samplerate=fs, channels=1, dtype='int16')
    with stream:
        while True:
            data, _ = stream.read(chunk_samples)
            rec_data.append(data)
            # Check if the current chunk is "quiet" enough:
            if np.abs(data).mean() < threshold:
                silent_chunks += 1
            else:
                silent_chunks = 0
            # If we detect enough consecutive quiet chunks, break:
            if silent_chunks * chunk_duration >= silence_duration:
                break
            # If recording exceeds maximum duration, break:
            if time.time() - start_time >= max_duration:
                break

    audio = np.concatenate(rec_data)
    with wave.open(output_filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit samples
        wf.setframerate(fs)
        wf.writeframes(audio.tobytes())

    print(f"Recording complete, saved to {output_filename}")
    return output_filename

def transcribe_audio_deepgram(filename):
    if not DEEPGRAM_API_KEY:
        raise RuntimeError("Set DEEPGRAM_API_KEY to use voice mode.")
    """
    Send the recorded WAV file to Deepgram for speech-to-text transcription.
    """
    url = "https://api.deepgram.com/v1/listen"
    headers = {
        "Authorization": f"Token {DEEPGRAM_API_KEY}",
        "Content-Type": "audio/wav"
    }
    with open(filename, "rb") as f:
        audio_data = f.read()

    response = requests.post(url, headers=headers, data=audio_data)
    if response.status_code == 200:
        result = response.json()
        try:
            transcript = result["results"]["channels"][0]["alternatives"][0]["transcript"]
            print("Transcription:", transcript)
            return transcript
        except Exception as e:
            print("Error parsing Deepgram response:", e)
            return ""
    else:
        print("Deepgram STT failed:", response.text)
        return ""
