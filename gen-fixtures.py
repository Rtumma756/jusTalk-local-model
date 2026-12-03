#!/usr/bin/env python3
"""Generate test audio fixtures with gTTS (fixture generation only — NOT part of
the local runtime pipeline). Converts to 16kHz mono WAV for the Whisper bench."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.expanduser('~/.local/lib/python3.12/site-packages'))
from gtts import gTTS

FIXTURES = [
    ('gtts-en', 'en', 'Good morning, how are you? The meeting starts at ten.'),
    ('gtts-hi', 'hi', 'नमस्ते, आप कैसे हैं? बैठक दस बजे शुरू होगी।'),
    ('gtts-te', 'te', 'నమస్కారం, మీరు ఎలా ఉన్నారు? సమావేశం పది గంటలకు ప్రారంభమవుతుంది.'),
    ('gtts-gu', 'gu', 'નમસ્તે, તમે કેમ છો? મીટિંગ દસ વાગ્યે શરૂ થશે.'),
]

os.makedirs('./results/audio', exist_ok=True)
for name, lang, text in FIXTURES:
    mp3 = f'./results/audio/{name}.mp3'
    wav = f'./results/audio/{name}.wav'
    print(f'[{name}] synthesising ({lang})...', flush=True)
    try:
        gTTS(text=text, lang=lang).save(mp3)
    except Exception as e:
        print(f'  FAILED: {e}')
        continue
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', mp3, '-ar', '16000', '-ac', '1', wav], check=True)
    print(f'  -> {wav}')
print('done')
