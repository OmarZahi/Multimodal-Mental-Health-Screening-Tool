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

# For playing MP3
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
    vad.set_mode(3)  # Aggressive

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

    # We'll track how many frames had speech to ensure min_speech_secs
    speech_frames_count = 0
    speech_frames_needed = int((min_speech_secs * sample_rate) / frame_size)

    while True:
        data = stream.read(frame_size, exception_on_overflow=False)
        frames.append(data)

        is_speech = vad.is_speech(data, sample_rate)
        if is_speech:
            speech_frames_count += 1

        ring_buffer.append(is_speech)

        # If we haven't reached the min speech frames, keep recording
        if speech_frames_count < speech_frames_needed:
            silence_start_time = None
            continue

        # Check for silence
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

    # Save to WAV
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
    # Simple test
    file_path = record_until_silence("user_audio.wav", silence_duration=3.0)
    print("Recorded file:", file_path)
