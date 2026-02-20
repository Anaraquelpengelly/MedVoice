"""
Unit tests for MedVoice Agent (app.py).

All heavy ML models are mocked so tests run without a GPU or model downloads.
"""

import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np

# ---------------------------------------------------------------------------
# Stub out gradio before importing app so the Blocks UI is never built
# ---------------------------------------------------------------------------
gradio_stub = types.ModuleType("gradio")
for _attr in (
    "Blocks",
    "Row",
    "Column",
    "State",
    "HTML",
    "Markdown",
    "Audio",
    "Image",
    "Textbox",
    "Button",
    "Chatbot",
):
    setattr(gradio_stub, _attr, MagicMock())

gradio_stub.Blocks.return_value.__enter__ = MagicMock(return_value=MagicMock())
gradio_stub.Blocks.return_value.__exit__ = MagicMock(return_value=False)
sys.modules.setdefault("gradio", gradio_stub)

# Stub loguru so tests don't create medvoice.log
loguru_stub = types.ModuleType("loguru")
loguru_stub.logger = MagicMock()
sys.modules.setdefault("loguru", loguru_stub)


import app  # noqa: E402  (must come after stubs)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_models(tts_pipeline=None):
    """Return a minimal fake _models dict."""
    return {
        "asr_processor": MagicMock(),
        "asr_model": MagicMock(),
        "vlm_processor": MagicMock(),
        "vlm_model": MagicMock(),
        "tts_pipeline": tts_pipeline,
        "device": "cpu",
    }


# ---------------------------------------------------------------------------
# build_chat_display
# ---------------------------------------------------------------------------


class TestBuildChatDisplay:
    def test_empty_history(self):
        assert app.build_chat_display([]) == []

    def test_none_history(self):
        assert app.build_chat_display(None) == []

    def test_single_turn(self):
        history = [("user", "hello"), ("assistant", "hi there")]
        result = app.build_chat_display(history)
        assert result == [("hello", "hi there")]

    def test_multiple_turns(self):
        history = [
            ("user", "q1"),
            ("assistant", "a1"),
            ("user", "q2"),
            ("assistant", "a2"),
        ]
        result = app.build_chat_display(history)
        assert result == [("q1", "a1"), ("q2", "a2")]


# ---------------------------------------------------------------------------
# clear_all
# ---------------------------------------------------------------------------


class TestClearAll:
    def test_returns_six_values(self):
        result = app.clear_all()
        assert len(result) == 6

    def test_resets_to_empty_state(self):
        audio, image, text, chat, audio_out, history = app.clear_all()
        assert audio is None
        assert image is None
        assert text == ""
        assert chat == []
        assert audio_out is None
        assert history == []


# ---------------------------------------------------------------------------
# transcribe_audio
# ---------------------------------------------------------------------------


class TestTranscribeAudio:
    def test_none_input_returns_empty_string(self):
        assert app.transcribe_audio(None) == ""

    def test_mono_16k_audio(self):
        fake_models = _make_models()
        fake_models["asr_processor"].return_value.to.return_value = {}
        fake_models["asr_model"].return_value.logits = MagicMock()

        with patch("app.load_models", return_value=fake_models):
            with patch(
                "torch.no_grad",
                return_value=MagicMock(
                    __enter__=MagicMock(return_value=None),
                    __exit__=MagicMock(return_value=False),
                ),
            ):
                fake_logits = MagicMock()
                fake_models["asr_model"].return_value = MagicMock(logits=fake_logits)

                with patch("torch.argmax", return_value=MagicMock()):
                    fake_models["asr_processor"].batch_decode.return_value = [
                        "  hello world  "
                    ]
                    waveform = np.zeros(16000, dtype=np.int16)
                    result = app.transcribe_audio((16000, waveform))

        assert result == "hello world"

    def test_stereo_audio_is_averaged_to_mono(self):
        """Stereo waveform (2-channel) should be reduced to mono before processing."""
        fake_models = _make_models()
        fake_models["asr_processor"].batch_decode.return_value = ["test"]

        captured = {}

        def fake_processor(waveform, sampling_rate, return_tensors):
            captured["ndim"] = waveform.ndim
            m = MagicMock()
            m.to.return_value = m
            return m

        fake_models["asr_processor"].side_effect = fake_processor

        with patch("app.load_models", return_value=fake_models):
            with patch(
                "torch.no_grad",
                return_value=MagicMock(
                    __enter__=MagicMock(return_value=None),
                    __exit__=MagicMock(return_value=False),
                ),
            ):
                with patch("torch.argmax", return_value=MagicMock()):
                    stereo = np.zeros((16000, 2), dtype=np.int16)
                    app.transcribe_audio((16000, stereo))

        assert captured.get("ndim") == 1

    def test_audio_resampled_when_not_16k(self):
        """Non-16kHz audio triggers torchaudio resampling."""
        fake_models = _make_models()
        fake_models["asr_processor"].batch_decode.return_value = ["resampled"]

        proc_mock = MagicMock()
        proc_mock.to.return_value = proc_mock
        fake_models["asr_processor"].return_value = proc_mock

        with patch("app.load_models", return_value=fake_models):
            with patch(
                "torch.no_grad",
                return_value=MagicMock(
                    __enter__=MagicMock(return_value=None),
                    __exit__=MagicMock(return_value=False),
                ),
            ):
                with patch("torch.argmax", return_value=MagicMock()):
                    with patch("torchaudio.functional.resample") as mock_resample:
                        mock_resample.return_value = MagicMock(
                            squeeze=MagicMock(
                                return_value=MagicMock(
                                    numpy=MagicMock(return_value=np.zeros(16000))
                                )
                            )
                        )
                        waveform = np.zeros(8000, dtype=np.int16)
                        app.transcribe_audio((8000, waveform))
                        mock_resample.assert_called_once()


# ---------------------------------------------------------------------------
# ask_medgemma
# ---------------------------------------------------------------------------


class TestAskMedgemma:
    def test_empty_question_returns_prompt(self):
        result = app.ask_medgemma("   ")
        assert result == "Please ask a question."

    def test_text_only_question(self):
        fake_models = _make_models()

        fake_inputs = MagicMock()
        fake_inputs.__getitem__ = MagicMock(return_value=MagicMock(shape=[-1, 5]))
        fake_inputs.to.return_value = fake_inputs

        fake_models["vlm_processor"].apply_chat_template.return_value = fake_inputs
        fake_output = MagicMock()
        fake_output.__getitem__ = MagicMock(
            return_value=MagicMock(__getitem__=MagicMock(return_value=[]))
        )
        fake_models["vlm_model"].generate.return_value = [MagicMock()]
        fake_models["vlm_processor"].decode.return_value = "  The answer  "

        with patch("app.load_models", return_value=fake_models):
            with patch(
                "torch.inference_mode",
                return_value=MagicMock(
                    __enter__=MagicMock(return_value=None),
                    __exit__=MagicMock(return_value=False),
                ),
            ):
                result = app.ask_medgemma("What is ibuprofen?")

        assert result == "The answer"

    def test_history_is_injected_into_messages(self):
        fake_models = _make_models()
        captured_messages = {}

        def fake_template(messages, **kwargs):
            captured_messages["messages"] = messages
            m = MagicMock()
            m.__getitem__ = MagicMock(return_value=MagicMock(shape=[-1, 3]))
            m.to.return_value = m
            return m

        fake_models["vlm_processor"].apply_chat_template.side_effect = fake_template
        fake_models["vlm_model"].generate.return_value = [MagicMock()]
        fake_models["vlm_processor"].decode.return_value = "answer"

        history = [("user", "prev question"), ("assistant", "prev answer")]

        with patch("app.load_models", return_value=fake_models):
            with patch(
                "torch.inference_mode",
                return_value=MagicMock(
                    __enter__=MagicMock(return_value=None),
                    __exit__=MagicMock(return_value=False),
                ),
            ):
                app.ask_medgemma("follow-up", history=history)

        roles = [m["role"] for m in captured_messages["messages"]]
        assert "system" in roles
        assert roles.count("user") >= 1

    def test_image_is_converted_from_numpy(self):
        fake_models = _make_models()
        fake_models["vlm_processor"].apply_chat_template.return_value = MagicMock(
            **{
                "__getitem__.return_value": MagicMock(shape=[-1, 3]),
                "to.return_value": MagicMock(),
            }
        )
        fake_models["vlm_model"].generate.return_value = [MagicMock()]
        fake_models["vlm_processor"].decode.return_value = "image answer"

        numpy_image = np.zeros((64, 64, 3), dtype=np.uint8)

        with patch("app.load_models", return_value=fake_models):
            with patch(
                "torch.inference_mode",
                return_value=MagicMock(
                    __enter__=MagicMock(return_value=None),
                    __exit__=MagicMock(return_value=False),
                ),
            ):
                with patch("PIL.Image.fromarray") as mock_fromarray:
                    mock_fromarray.return_value = MagicMock()
                    app.ask_medgemma("Describe this image", image=numpy_image)
                    mock_fromarray.assert_called_once_with(numpy_image)


# ---------------------------------------------------------------------------
# synthesise_speech
# ---------------------------------------------------------------------------


class TestSynthesiseSpeech:
    def test_returns_none_when_tts_pipeline_is_none(self):
        fake_models = _make_models(tts_pipeline=None)
        with patch("app.load_models", return_value=fake_models):
            assert app.synthesise_speech("hello") is None

    def test_returns_none_for_empty_text(self):
        fake_models = _make_models(tts_pipeline=MagicMock())
        with patch("app.load_models", return_value=fake_models):
            assert app.synthesise_speech("   ") is None

    def test_returns_audio_tuple(self):
        chunk = np.ones(24000, dtype=np.float32)
        fake_pipeline = MagicMock(return_value=[("_", "_", chunk)])
        fake_models = _make_models(tts_pipeline=fake_pipeline)

        with patch("app.load_models", return_value=fake_models):
            result = app.synthesise_speech("Hello world")

        assert result is not None
        sample_rate, audio = result
        assert sample_rate == 24000
        assert isinstance(audio, np.ndarray)

    def test_multiple_chunks_are_concatenated(self):
        chunk = np.ones(100, dtype=np.float32)
        fake_pipeline = MagicMock(return_value=[("_", "_", chunk), ("_", "_", chunk)])
        fake_models = _make_models(tts_pipeline=fake_pipeline)

        with patch("app.load_models", return_value=fake_models):
            _, audio = app.synthesise_speech("Two chunks")

        assert len(audio) == 200

    def test_returns_none_when_no_chunks_produced(self):
        fake_pipeline = MagicMock(return_value=[])
        fake_models = _make_models(tts_pipeline=fake_pipeline)

        with patch("app.load_models", return_value=fake_models):
            assert app.synthesise_speech("silent") is None


# ---------------------------------------------------------------------------
# full_pipeline
# ---------------------------------------------------------------------------


class TestFullPipeline:
    def test_empty_text_and_no_audio_returns_early(self):
        transcript, answer, audio_out, history = app.full_pipeline(None, None, "", [])
        assert transcript == ""
        assert "speak or type" in answer.lower()
        assert audio_out is None

    def test_whitespace_text_returns_early(self):
        _, answer, _, _ = app.full_pipeline(None, None, "   ", [])
        assert "speak or type" in answer.lower()

    def test_text_input_used_when_no_audio(self):
        with patch("app.ask_medgemma", return_value="answer text") as mock_ask:
            with patch("app.synthesise_speech", return_value=None):
                transcript, answer, _, history = app.full_pipeline(
                    None, None, "Is aspirin safe?", []
                )

        assert transcript == "Is aspirin safe?"
        mock_ask.assert_called_once_with("Is aspirin safe?", image=None, history=[])

    def test_audio_takes_priority_over_text(self):
        audio_input = (16000, np.zeros(16000, dtype=np.int16))

        with patch("app.transcribe_audio", return_value="transcribed text") as mock_asr:
            with patch("app.ask_medgemma", return_value="model answer"):
                with patch("app.synthesise_speech", return_value=None):
                    transcript, _, _, _ = app.full_pipeline(
                        audio_input, None, "ignored text", []
                    )

        mock_asr.assert_called_once_with(audio_input)
        assert transcript == "transcribed text"

    def test_history_is_appended(self):
        prior = [("user", "q0"), ("assistant", "a0")]

        with patch("app.ask_medgemma", return_value="new answer"):
            with patch("app.synthesise_speech", return_value=None):
                _, _, _, new_history = app.full_pipeline(
                    None, None, "new question", prior
                )

        assert len(new_history) == 4
        assert new_history[-2] == ("user", "new question")
        assert new_history[-1] == ("assistant", "new answer")

    def test_audio_output_passed_through(self):
        audio_tuple = (24000, np.ones(100))

        with patch("app.ask_medgemma", return_value="answer"):
            with patch("app.synthesise_speech", return_value=audio_tuple):
                _, _, audio_out, _ = app.full_pipeline(None, None, "question", [])

        assert audio_out == audio_tuple


# ---------------------------------------------------------------------------
# run_agent
# ---------------------------------------------------------------------------


class TestRunAgent:
    def test_chat_display_formatted_correctly(self):
        history_after = [("user", "hi"), ("assistant", "hello")]

        with patch(
            "app.full_pipeline", return_value=("hi", "hello", None, history_after)
        ):
            transcript, chat, audio_out, history = app.run_agent(None, None, "hi", [])

        assert transcript == "hi"
        assert chat == [("hi", "hello")]
        assert audio_out is None
        assert history == history_after
