"""
MedVoice Agent
==============
A multimodal medical voice assistant built with:
  - MedASR  (google/medasr)          → speech-to-text
  - MedGemma 1.5 4B (google/medgemma-1.5-4b-it) → medical reasoning + image understanding
  - Kokoro-82M                        → text-to-speech

Run locally:
    pip install -r requirements.txt
    python app.py

For HuggingFace Spaces (ZeroGPU):
    - Set SPACE_ID env var and use the @spaces.GPU decorator (already applied).
    - Requires HF PRO ($9/mo) for reasonable daily quota.
"""

import gradio as gr
import numpy as np
import torch
from loguru import logger

logger.add("medvoice.log", rotation="10 MB", retention="7 days", level="DEBUG")

# ── Optional: ZeroGPU support for HuggingFace Spaces ───────────────────────
try:
    import spaces

    ZEROGPU = True
except ImportError:
    ZEROGPU = False

    # Stub decorator so the code works locally too
    class spaces:
        @staticmethod
        def GPU(fn):
            return fn


# ── Model loading (lazy, cached) ────────────────────────────────────────────
_models = {}


def load_models():
    """Load all three models once and cache them."""
    if _models:
        return _models

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    logger.info("Loading MedASR …")
    from transformers import AutoModelForCTC, AutoProcessor

    asr_processor = AutoProcessor.from_pretrained("google/medasr")
    asr_model = AutoModelForCTC.from_pretrained("google/medasr").to(device)

    logger.info("Loading MedGemma 1.5 4B …")
    from transformers import AutoModelForImageTextToText
    from transformers import AutoProcessor as VLMProcessor

    vlm_processor = VLMProcessor.from_pretrained("google/medgemma-1.5-4b-it")
    vlm_model = AutoModelForImageTextToText.from_pretrained(
        "google/medgemma-1.5-4b-it", torch_dtype=dtype, device_map="auto"
    )

    logger.info("Loading Kokoro TTS …")
    # Kokoro is available via the `kokoro` pip package
    try:
        from kokoro import KPipeline

        tts_pipeline = KPipeline(lang_code="en-us")
    except ImportError:
        tts_pipeline = None
        logger.warning("Kokoro not installed – text responses only. pip install kokoro")

    _models.update(
        {
            "asr_processor": asr_processor,
            "asr_model": asr_model,
            "vlm_processor": vlm_processor,
            "vlm_model": vlm_model,
            "tts_pipeline": tts_pipeline,
            "device": device,
        }
    )
    return _models


# ── Core pipeline ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a knowledgeable medical assistant.
Answer questions about symptoms, medications, conditions, and medical images clearly and accurately.
Always remind the user that your answers are for informational purposes only and do not replace
professional medical advice. Be concise but thorough."""


@spaces.GPU
def transcribe_audio(audio_input):
    """MedASR: audio → text."""
    if audio_input is None:
        return ""

    logger.debug("transcribe_audio: starting transcription")
    m = load_models()
    sample_rate, waveform = audio_input  # Gradio gives (sr, np.array)

    # Convert to float32 mono
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    waveform = waveform.astype(np.float32)

    # MedASR expects 16 kHz
    if sample_rate != 16000:
        import torchaudio

        waveform_t = torch.from_numpy(waveform).unsqueeze(0)
        waveform_t = torchaudio.functional.resample(waveform_t, sample_rate, 16000)
        waveform = waveform_t.squeeze().numpy()

    inputs = m["asr_processor"](waveform, sampling_rate=16000, return_tensors="pt").to(
        m["device"]
    )

    with torch.no_grad():
        logits = m["asr_model"](**inputs).logits

    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = m["asr_processor"].batch_decode(predicted_ids)[0]
    logger.info("transcribe_audio: '{}'", transcription.strip())
    return transcription.strip()


@spaces.GPU
def ask_medgemma(question: str, image=None, history: list = None):
    """MedGemma 1.5: (text + optional image) → answer text."""
    if not question.strip():
        return "Please ask a question."

    logger.info(
        "ask_medgemma: question='{}' has_image={} history_turns={}",
        question,
        image is not None,
        len(history or []),
    )
    m = load_models()

    # Build message list
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Inject prior turns (text only for simplicity)
    for role, content in history or []:
        messages.append({"role": role, "content": content})

    # Current user turn
    if image is not None:
        from PIL import Image as PILImage

        if not isinstance(image, PILImage.Image):
            image = PILImage.fromarray(image)
        user_content = [
            {"type": "image", "image": image},
            {"type": "text", "text": question},
        ]
    else:
        user_content = question

    messages.append({"role": "user", "content": user_content})

    # Tokenise
    inputs = (
        m["vlm_processor"]
        .apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        .to(m["vlm_model"].device)
    )

    input_len = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        output = m["vlm_model"].generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
        )

    answer = m["vlm_processor"].decode(output[0][input_len:], skip_special_tokens=True)
    logger.debug("ask_medgemma: answer length={} chars", len(answer.strip()))
    return answer.strip()


@spaces.GPU
def synthesise_speech(text: str):
    """Kokoro TTS: text → (sample_rate, audio_array) or None."""
    m = load_models()
    if m["tts_pipeline"] is None or not text.strip():
        return None
    logger.debug("synthesise_speech: synthesising {} chars", len(text))

    # Kokoro returns an iterable of audio chunks
    audio_chunks = []
    for _, _, audio in m["tts_pipeline"](text, voice="af_heart"):
        audio_chunks.append(audio)

    if not audio_chunks:
        return None

    combined = np.concatenate(audio_chunks)
    # Kokoro outputs at 24 kHz
    return (24000, combined)


# ── Gradio UI ────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@300;400;500&display=swap');

:root {
    --bg:        #0d1117;
    --surface:   #161b22;
    --border:    #21262d;
    --accent:    #3fb950;
    --accent2:   #58a6ff;
    --danger:    #f85149;
    --text:      #e6edf3;
    --muted:     #8b949e;
    --radius:    12px;
}

body, .gradio-container {
    background: var(--bg) !important;
    font-family: 'DM Mono', monospace !important;
    color: var(--text) !important;
}

/* Header */
.header-block {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.5rem;
}
.header-block h1 {
    font-family: 'DM Serif Display', serif !important;
    font-size: 2.8rem;
    color: var(--text);
    letter-spacing: -0.02em;
    margin: 0 0 0.3rem;
}
.header-block h1 span { color: var(--accent); }
.header-block p {
    color: var(--muted);
    font-size: 0.85rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

/* Panels */
.gr-panel, .gr-box, .gr-block {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

/* Labels */
label { color: var(--muted) !important; font-size: 0.75rem !important; letter-spacing: 0.06em; text-transform: uppercase; }

/* Buttons */
button.primary {
    background: var(--accent) !important;
    color: #0d1117 !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Mono', monospace !important;
    font-weight: 500 !important;
    letter-spacing: 0.04em;
}
button.secondary {
    background: transparent !important;
    border: 1px solid var(--border) !important;
    color: var(--muted) !important;
    border-radius: 8px !important;
}

/* Chatbot */
.message.user { background: #1c2128 !important; border-color: var(--border) !important; }
.message.bot  { background: #0f1923 !important; border-color: #1d3a2f !important; border-left: 3px solid var(--accent) !important; }

/* Transcript box */
#transcript textarea {
    background: #0d1117 !important;
    border: 1px solid var(--border) !important;
    color: var(--accent2) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.9rem;
}

/* Audio */
audio { width: 100% !important; }

/* Disclaimer */
.disclaimer {
    margin-top: 1.5rem;
    padding: 0.8rem 1.2rem;
    background: #1a1006;
    border: 1px solid #3d2b00;
    border-radius: 8px;
    font-size: 0.75rem;
    color: #d29922;
    letter-spacing: 0.02em;
}
"""


def full_pipeline(audio_input, image_input, text_input, history):
    """
    Orchestrates the full pipeline:
      1. Transcribe audio (if provided), else use text input
      2. Query MedGemma with text + optional image
      3. Synthesise speech response
      4. Update chat history
    Returns: (transcript, answer_text, audio_out, updated_history)
    """
    # Step 1 – Get question text
    if audio_input is not None:
        question = transcribe_audio(audio_input)
    else:
        question = text_input or ""

    if not question.strip():
        logger.warning("full_pipeline: empty question received")
        return "", "Please speak or type a question first.", None, history

    logger.info("full_pipeline: processing question='{}'", question)

    # Step 2 – Ask MedGemma
    answer = ask_medgemma(question, image=image_input, history=history)

    # Step 3 – TTS
    audio_out = synthesise_speech(answer)

    # Step 4 – Update history
    updated_history = list(history or []) + [
        ("user", question),
        ("assistant", answer),
    ]

    logger.info("full_pipeline: done, history_turns={}", len(updated_history))
    return question, answer, audio_out, updated_history


def build_chat_display(history):
    """Convert history list to Gradio chatbot format."""
    return (
        [(u, a) for (r1, u), (r2, a) in zip(history[::2], history[1::2])]
        if history
        else []
    )


def run_agent(audio_input, image_input, text_input, history):
    transcript, answer, audio_out, new_history = full_pipeline(
        audio_input, image_input, text_input, history
    )
    chat_display = build_chat_display(new_history)
    return transcript, chat_display, audio_out, new_history


def clear_all():
    return None, None, "", [], None, []


# ── Layout ───────────────────────────────────────────────────────────────────

with gr.Blocks(title="MedVoice Agent") as demo:
    history_state = gr.State([])

    gr.HTML("""
    <div class="header-block">
        <h1>Med<span>Voice</span></h1>
        <p>Medical AI assistant · Voice + Image · Powered by MedASR &amp; MedGemma 1.5</p>
    </div>
    """)

    with gr.Row():
        # ── Left column: inputs ──────────────────────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### 🎙 Speak your question")
            audio_in = gr.Audio(
                sources=["microphone"],
                type="numpy",
                label="Hold to record",
            )

            gr.Markdown("### 📷 Upload a medical image *(optional)*")
            image_in = gr.Image(
                sources=["upload", "webcam"],
                type="numpy",
                label="Skin, X-ray, lab report, etc.",
            )

            gr.Markdown("### ⌨ Or type instead")
            text_in = gr.Textbox(
                placeholder="e.g. What could this rash be?",
                lines=2,
                elem_id="transcript",
                label="Text input",
                show_label=True,
            )

            with gr.Row():
                submit_btn = gr.Button("Ask", variant="primary")
                clear_btn = gr.Button("Clear", variant="secondary")

        # ── Right column: outputs ────────────────────────────────────────────
        with gr.Column(scale=2):
            gr.Markdown("### 📝 Transcription")
            transcript_out = gr.Textbox(
                label="What MedASR heard",
                interactive=False,
                elem_id="transcript",
            )

            gr.Markdown("### 💬 Conversation")
            chatbot = gr.Chatbot(
                label="",
                height=380,
            )

            gr.Markdown("### 🔊 Voice response")
            audio_out = gr.Audio(
                label="MedVoice reply",
                autoplay=True,
                interactive=False,
            )

    gr.HTML("""
    <div class="disclaimer">
        ⚠ <strong>Medical Disclaimer:</strong> MedVoice is an AI research prototype and is NOT a substitute
        for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare
        provider. Do not input personally identifiable patient data.
    </div>
    """)

    # ── Events ───────────────────────────────────────────────────────────────
    submit_btn.click(
        fn=run_agent,
        inputs=[audio_in, image_in, text_in, history_state],
        outputs=[transcript_out, chatbot, audio_out, history_state],
    )

    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[audio_in, image_in, text_in, chatbot, audio_out, history_state],
    )

if __name__ == "__main__":
    # Share=True gives a public Gradio link for 72 hrs – great for phone testing
    demo.launch(share=True, server_port=7860, css=CUSTOM_CSS, pwa=True)
