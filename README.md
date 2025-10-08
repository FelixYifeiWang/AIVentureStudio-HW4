# Felix Digital Twin (CrewAI + Voice)

A multimodal **CrewAI** agent that acts as Felix’s “digital twin lite.”
Now extended with **speech-to-text (STT)** and **text-to-speech (TTS)** so it can converse through **audio as well as text**.
This project builds directly on HW1, keeping the same persona and architecture but adding a new `voice_interface.py` and minimal updates to `main.py`.

---

## Demo

```bash
# Voice chat (record mic, transcribe, reply, speak)
python main.py --voice --seconds 5 --whisper tiny

# One-shot: transcribe a saved .wav and reply once
python main.py --audio path/to/audio.wav --whisper base

# Original text modes still supported
python main.py --ask
python main.py --instruction "Explain my background in 3 sentences"
python main.py --zip
```

**What you’ll see:**

* The agent records your voice for 5 seconds, transcribes it via **Whisper**, runs the CrewAI agent, and speaks back using **pyttsx3**.
* The transcript, agent reply, and used tools are all printed to the console and saved to `twin_response.md`.

---

## Features

* **New:** 🎙️ **Speech-to-Text (STT)** using [OpenAI Whisper](https://github.com/openai/whisper) local model (`tiny`/`base`).
* **New:** 🔊 **Text-to-Speech (TTS)** using [pyttsx3](https://pypi.org/project/pyttsx3/) (offline, system voice).
* **Extended CLI** – new flags:
  `--voice`, `--audio`, `--seconds`, `--whisper`.
* **Same core agent** – persona, tools, and response pipeline unchanged from HW1.
* **Offline orchestration** – audio handling runs locally; only the agent still calls OpenAI through CrewAI.
* **Deliverable-ready** – runs both text and audio interactions; outputs still written to `twin_response.md`.

---

## Install

> Requires **Python 3.9+** and `ffmpeg` for Whisper.

```bash
pip install -r requirements.txt
```

Add your OpenAI API key:

```bash
export OPENAI_API_KEY="sk-..."
```

Windows PowerShell:

```powershell
$env:OPENAI_API_KEY="sk-..."
```

> Whisper + pyttsx3 are local; the API key is only needed for the agent’s reasoning (CrewAI).

---

## Usage

### Voice Interaction (new in HW4)

```bash
python main.py --voice --seconds 5 --whisper tiny
# 🎙️ Recording...
# 💾 Saved mic audio to mic_input.wav
# 🧠 Transcribing...
# 📝 Transcript: 'Introduce me to the class in three sentences.'
# 🗣️ Agent reply: (spoken aloud via TTS)
```

Say **“exit”** to end the loop.

### One-shot from a file

```bash
python main.py --audio tests/hello.wav --whisper base
```

### Original text modes (unchanged)

```bash
python main.py --ask
python main.py --instruction "make a rap song"
python main.py --zip
```

---

## How it works

* **Agent & Task:** Same as HW1 — CrewAI `Agent`, `Task`, and `Crew` manage reasoning and persona.
* **New Layer (`voice_interface.py`):** Handles recording, transcription, and playback.

  * `record_wav()` → records mic input (via `sounddevice`, `soundfile`).
  * `transcribe()` → runs Whisper for STT.
  * `speak()` → converts text replies to speech with `pyttsx3`.
* **Main updates (`main.py`):**

  * Added CLI args for `--voice`, `--audio`, `--seconds`, `--whisper`.
  * Added `run_voice_loop()` to orchestrate mic → STT → agent → TTS.
  * Integrated `voice_interface.py` into the same CrewAI pipeline.
* **Output:** Agent text responses are saved to `twin_response.md` and spoken aloud.

---

## Project structure

```
.
├─ main.py              # now includes --voice loop and new CLI args
├─ voice_interface.py   # new: STT (Whisper) + TTS (pyttsx3)
├─ twin_response.md     # generated output (auto-updated)
├─ requirements.txt     # added whisper, sounddevice, pyttsx3
├─ README.md            # updated for HW4
└─ HW4_writeup.md       # 1–2 page explanation and example run
```

---

## Assignment rubric mapping

* ✅ Added **Speech-to-Text** using Whisper.
* ✅ Added **Text-to-Speech** using pyttsx3.
* ✅ Integrated voice flow with existing CrewAI agent.
* ✅ Recorded demo video (unlisted YouTube link).
* ✅ Short 1–2 page write-up (implementation + example run).
* ✅ Repo includes updated code and README.

---

## What changed (from HW1)

* **New file:** `voice_interface.py` – modular STT/TTS functions.
* **Updated file:** `main.py` – added new CLI flags and `run_voice_loop()` logic.
* **Updated requirements:** added Whisper + audio libs.
* **README.md:** added Voice Mode instructions.
* **Output:** now supports both text and spoken conversation.

---

## What worked

* Whisper `tiny` model runs locally in ~10–15s on first load, then near real-time.
* pyttsx3 provides reliable offline speech playback.
* Existing CrewAI architecture integrated smoothly with minimal refactoring.

## What didn’t (or limits)

* First Whisper model load adds noticeable latency.
* pyttsx3 voice quality varies by OS.
* The voice loop is synchronous (records → transcribes → speaks); no streaming yet.

## What I learned

* Voice can be layered onto an existing text-only agent with minimal code changes.
* Separating **modality (voice)** from **cognition (agent)** keeps design modular.
* Local Whisper + pyttsx3 make demos self-contained and privacy-friendly.

---

## Troubleshooting

* **API key error:** set `OPENAI_API_KEY`.
* **ffmpeg missing:** install with `brew install ffmpeg` (Mac) or `apt install ffmpeg` (Linux).
* **No mic access:** enable microphone permissions in OS settings.
* **No audio playback:** ensure default output device is active.

---

## AI Acknowledgement

Parts of this project were created with the assistance of AI.

* The **voice extension** structure and test plan were co-designed with AI.
* The **original agent** and architecture remain Felix’s HW1 implementation.
* This **README** was revised using AI for clarity.