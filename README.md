---
title: MedVoice Agent
emoji: 🩺
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: "4.44.0"
app_file: app.py
pinned: false
license: apache-2.0
hardware: zero-gpu
---

# MedVoice Agent 🩺

A multimodal medical voice assistant powered by Google's open medical AI stack:

| Component | Model | Role |
|-----------|-------|------|
| Speech-to-Text | `google/medasr` | Transcribes medical speech with low WER on clinical terminology |
| Medical Reasoning | `google/medgemma-1.5-4b-it` | Answers medical questions + interprets images |
| Text-to-Speech | Kokoro-82M | Converts answers back to natural speech |

## Features
- 🎙 Voice input via microphone (works on phone browsers)
- 📷 Image upload — skin lesions, X-rays, lab reports, etc.
- ⌨ Text fallback input
- 🔊 Spoken voice responses
- 💬 Multi-turn conversation history

## ⚠ Disclaimer
This is a **research prototype only**. It is NOT a medical device and must NOT be used for clinical decisions. Always consult a qualified healthcare professional.
