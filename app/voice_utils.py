<<<<<<< HEAD
import requests
import sounddevice as sd
import numpy as np
import wave
from playsound import playsound

# Replace with your actual ElevenLabs API key and desired Voice ID
ELEVENLABS_API_KEY = "sk_7a1290b4eaa3b1a4db6658d55e609f1ebf961edd15a53482"
VOICE_ID = "iCrDUkL56s3C8sCRl7wb"

# Replace with your actual Deepgram API key
DEEPGRAM_API_KEY = "f3e3d16ce88e0acee868fe02f613277eca21d59f"

def text_to_speech_elevenlabs(text, output_filename="response.mp3"):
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

def record_until_silence(output_filename="user_audio.wav", silence_duration=1.0, threshold=500, fs=16000):
    """
    Continuously record from the server's microphone until we detect
    'silence_duration' seconds of low audio level. Then save to a WAV file.
    """
    print("Recording... Speak now.")
    rec_data = []
    silent_chunks = 0
    chunk_duration = 0.5  # seconds
    chunk_samples = int(fs * chunk_duration)

    stream = sd.InputStream(samplerate=fs, channels=1, dtype='int16')
    with stream:
        while True:
            data, _ = stream.read(chunk_samples)
            rec_data.append(data)

            # Evaluate volume
            if np.abs(data).mean() < threshold:
                silent_chunks += 1
            else:
                silent_chunks = 0

            # If we've had enough silent chunks, break
            if silent_chunks * chunk_duration >= silence_duration:
                break

    audio = np.concatenate(rec_data)

    # Save to WAV file
    with wave.open(output_filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(fs)
        wf.writeframes(audio.tobytes())

    print(f"Recording complete, saved to {output_filename}")
    return output_filename

def transcribe_audio_deepgram(filename):
    """
    Send the recorded WAV file to Deepgram for STT and return the transcript.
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
=======
import pyaudio
import wave
import webrtcvad
import collections
import time
import struct
import boto3
import os

from io import StringIO
import sys
from stt.scripts.asr.transcribe_file import main as transcribe_file_main

from pydub import AudioSegment
from pydub.playback import play

def record_until_silence(
    output_filename="user_audio.wav",
    sample_rate=16000,
    frame_duration_ms=20,
    silence_duration=1.0,
    min_speech_secs=0.3
):
    """
    Records audio until the user stops speaking, based on silence detection.

    Args:
        output_filename (str): WAV file to write to.
        sample_rate (int): Must be 8000, 16000, 32000, or 48000.
        frame_duration_ms (int): Frame duration in ms (10,20,30).
        silence_duration (float): # of silent secs before we stop.
        min_speech_secs (float): # of secs of speech needed before we allow stop by silence.

    Increase `silence_duration` to give user more time to speak at the start.
    Increase `min_speech_secs` to ensure we capture at least some speech time before stopping.
    """
    if sample_rate not in [8000, 16000, 32000, 48000]:
        raise ValueError("Sample rate must be 8000, 16000, 32000, or 48000.")
    if frame_duration_ms not in [10, 20, 30]:
        raise ValueError("Frame duration must be 10, 20, or 30 ms.")

    frame_size = int(sample_rate * frame_duration_ms / 1000)
    chunk_size = frame_size * 2

    audio = pyaudio.PyAudio()
    vad = webrtcvad.Vad()
    vad.set_mode(3)  

    stream = audio.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=sample_rate,
        input=True,
        frames_per_buffer=frame_size
    )

    print("[INFO] Recording... Speak into the microphone.")
    frames = []
    ring_buffer = collections.deque(maxlen=int(silence_duration * 1000 / frame_duration_ms))
    silence_start_time = None

    speech_frames_count = 0
    speech_frames_needed = int((min_speech_secs * sample_rate) / frame_size)

    while True:
        data = stream.read(frame_size, exception_on_overflow=False)
        frames.append(data)

        is_speech = vad.is_speech(data, sample_rate)
        if is_speech:
            speech_frames_count += 1

        ring_buffer.append(is_speech)

        if speech_frames_count < speech_frames_needed:
            silence_start_time = None
            continue

        if all(not speech for speech in ring_buffer):
            if silence_start_time is None:
                silence_start_time = time.time()
            elif time.time() - silence_start_time > silence_duration:
                print("[INFO] Silence detected. Stopping recording.")
                break
        else:
            silence_start_time = None

    stream.stop_stream()
    stream.close()
    audio.terminate()

    with wave.open(output_filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(audio.get_sample_size(pyaudio.paInt16))
        wf.setframerate(sample_rate)
        wf.writeframes(b"".join(frames))

    print(f"[INFO] Audio saved as {output_filename}.")
    return output_filename


def transcribe_audio_riva(audio_file: str, api_key: str, server_url: str = "grpc.nvcf.nvidia.com:443") -> str:
    """
    Transcribes an audio file using NVIDIA Riva. Captures stdout from transcribe_file_main().
    """
    sys.argv = [
        "transcribe_file.py",
        "--server", server_url,
        "--use-ssl",
        "--metadata", "function-id", "1598d209-5e27-4d3c-8079-4751568b1081",
        "--metadata", "authorization", f"Bearer {api_key}",
        "--language-code", "en-US",
        "--input-file", audio_file,
    ]

    backup_stdout = sys.stdout
    mystdout = StringIO()
    sys.stdout = mystdout

    try:
        transcribe_file_main()
    except SystemExit:
        pass
    finally:
        sys.stdout = backup_stdout

    output = mystdout.getvalue().strip()
    lines = output.split("\n")
    recognized_text = ""
    for line in reversed(lines):
        line = line.strip()
        if line:
            recognized_text = line
            break

    print("[INFO] Riva Transcription Output:\n", output)
    print("[INFO] Final recognized text assumed to be:", recognized_text)
    return recognized_text

def generate_speech(
    text: str,
    output_filename="response.mp3",
    voice_id="Amy",
    speed="fast"
):
    """
    Synthesize speech using Amazon Polly and save as MP3.
    Speed can be 'x-slow', 'slow', 'medium', 'fast', 'x-fast'.
    """
    ssml_text = f"<speak><prosody rate='{speed}'>{text}</prosody></speak>"

    polly = boto3.client('polly')
    response = polly.synthesize_speech(
        Text=ssml_text,
        TextType='ssml',
        OutputFormat='mp3',
        VoiceId=voice_id
    )
    with open(output_filename, 'wb') as f:
        f.write(response['AudioStream'].read())

    print(f"[TTS] Generated '{output_filename}' with text (SSML, rate={speed}):\n{text}")

def play_audio(file_path):
    """
    Plays an MP3 via pydub. Ensure FFmpeg is in PATH or set AudioSegment.ffmpeg.
    """
    if not os.path.exists(file_path):
        print(f"[ERROR] File '{file_path}' not found.")
        return

    audio_segment = AudioSegment.from_file(file_path, format="mp3")
    play(audio_segment)


if __name__ == "__main__":
    file_path = record_until_silence("user_audio.wav", silence_duration=3.0)
    print("Recorded file:", file_path)
>>>>>>> b5438c9a84205d64d24036f5de36835f00ac2d96
