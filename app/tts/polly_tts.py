#!/usr/bin/env python3

"""
TTS.py

Use Amazon Polly to generate speech from text.
Requires AWS credentials (aws configure or environment variables).
"""

import boto3

def generate_speech(text: str, output_filename="response.mp3", voice_id="Amy"):
    """
    Synthesize speech using Amazon Polly and save as MP3.
    """
    polly = boto3.client('polly')
    response = polly.synthesize_speech(
        Text=text,
        OutputFormat='mp3',
        VoiceId=voice_id
    )
    with open(output_filename, 'wb') as f:
        f.write(response['AudioStream'].read())

    print(f"[TTS] Generated '{output_filename}' with text:\n{text}")

if __name__ == "__main__":
    # Quick test
    generate_speech("Hello from Polly!", "test_speech.mp3", "Amy")
