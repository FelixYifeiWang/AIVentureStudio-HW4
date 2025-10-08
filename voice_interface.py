# voice_interface.py
from pathlib import Path
import sounddevice as sd
import soundfile as sf
import pyttsx3
import whisper

SAMPLE_RATE = 16_000
CHANNELS = 1

# lazy singletons so model and engine load once
_whisper_model = None
_tts_engine = None

def _get_tts():
    global _tts_engine
    if _tts_engine is None:
        _tts_engine = pyttsx3.init()
        _tts_engine.setProperty("rate", 185)  # a bit brisk
    return _tts_engine

def speak(text: str) -> None:
    """Offline TTS to speakers."""
    eng = _get_tts()
    eng.say(text)
    eng.runAndWait()

def record_wav(out_path: str = "mic_input.wav", seconds: int = 6) -> str:
    """Record N seconds from default mic and save to WAV."""
    print(f"🎙️ Recording {seconds}s... (speak now)")
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                   channels=CHANNELS, dtype="float32")
    sd.wait()
    sf.write(out_path, audio, SAMPLE_RATE)
    print(f"💾 Saved mic audio to {out_path}")
    return out_path

def _get_whisper(name: str = "base"):
    global _whisper_model
    if _whisper_model is None:
        print(f"⬇️ Loading Whisper model '{name}' (first time may take a bit)...")
        _whisper_model = whisper.load_model(name)
    return _whisper_model

def transcribe(audio_path: str, model_size: str = "base") -> str:
    """Run Whisper transcription on an audio file."""
    model = _get_whisper(model_size)
    print("🧠 Transcribing...")
    result = model.transcribe(str(audio_path), fp16=False)
    text = (result.get("text") or "").strip()
    print(f"📝 Transcript: {text!r}")
    return text
