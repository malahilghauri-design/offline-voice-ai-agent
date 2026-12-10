"""Tests for the offline voice agent.

Unit tests use small fake STT/LLM/TTS stand-ins so they run without model
downloads. The real pipeline is exercised by scripts/run_evaluation.py,
which needs the models installed.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import VoiceAgent
from src.tts import VOICES, list_voices
from src.wer import mean_wer, pooled_wer, wer


def test_wer_identical():
    assert wer("hello world", "hello world") == 0.0


def test_wer_one_substitution():
    assert wer("hello world", "hello there") == 0.5


def test_wer_empty_reference():
    assert wer("", "") == 0.0
    assert wer("", "hello") == 1.0


def test_wer_deletion():
    assert wer("one two three", "one two") == 1 / 3


def test_wer_urdu_codepoint_normalisation():
    # Reference uses Urdu keheh (U+06A9) and Urdu yeh (U+06CC).
    # Hypothesis uses Arabic kaf (U+0643) and Arabic yeh (U+064A).
    # The words sound and look the same, so the WER is 0.0.
    ref = "\u067e\u0627\u06a9\u0633\u062a\u0627\u0646 \u06a9\u0627 \u06cc\u06c1"
    hyp = "\u067e\u0627\u0643\u0633\u062a\u0627\u0646 \u0643\u0627 \u064a\u06c1"
    assert wer(ref, hyp) == 0.0
    # With normalisation off, the same pair scores as three substitutions.
    assert wer(ref, hyp, normalize=False) == 1.0


def test_wer_tatweel_and_diacritic_ignored():
    ref = "\u06a9\u062a\u0627\u0628"  # kitab, Urdu keheh
    hyp_tatweel = "\u06a9\u0640\u062a\u0627\u0628"  # tatweel inserted
    hyp_diacritic = "\u06a9\u0650\u062a\u0627\u0628"  # kasra added
    assert wer(ref, hyp_tatweel) == 0.0
    assert wer(ref, hyp_diacritic) == 0.0


def test_wer_punctuation_stripped_option():
    assert wer("hello world.", "hello world") == 0.5
    assert wer("hello world.", "hello world", strip_punctuation=True) == 0.0


def test_mean_vs_pooled_wer():
    pairs = [("one two three", "one two"), ("a b", "a b c")]
    # Mean of per-sentence WERs: (1/3 + 1/2) / 2 = 5/12.
    assert mean_wer(pairs) == pytest.approx(5 / 12)
    # Pooled WER: 2 edits over 5 reference words = 0.4.
    assert pooled_wer(pairs) == 0.4


def test_sentence_files_have_twenty_sentences():
    root = Path(__file__).resolve().parent.parent
    expected_first = {
        "en": [
            "The weather is pleasant today.",
            "What is the capital of France?",
            "Please turn off the lights.",
        ],
        "ur": [
            "آج موسم اچھا ہے۔",
            "پاکستان کا دارالحکومت کونسا ہے؟",
            "مہربانی کر کے بتی بند کر دیں۔",
        ],
    }
    for lang, first_three in expected_first.items():
        path = root / "data" / f"sentences_{lang}.txt"
        sentences = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        assert len(sentences) == 20
        assert sentences[:3] == first_three
        assert len(set(sentences)) == 20  # no repeated sentence


def test_voices_cover_urdu_and_english():
    voices = list_voices()
    assert "en" in voices
    assert "ur" in voices


class FakeTranscriber:
    def transcribe(self, audio_path, language=None):
        return "hello, how are you?", "en", 0.99


class FakeLLM:
    def reply(self, text, max_tokens=80):
        return "I am doing well, thank you."


class FakeSpeaker:
    def synthesize(self, text, out_path):
        Path(out_path).write_bytes(b"RIFFfake-wav")
        return out_path


def test_agent_handle_audio_with_fakes(tmp_path):
    agent = VoiceAgent.__new__(VoiceAgent)
    agent.transcriber = FakeTranscriber()
    agent.llm = FakeLLM()
    agent.lang = "en"
    agent._speakers = {"en": FakeSpeaker()}
    out = tmp_path / "reply.wav"
    result = agent.handle_audio("dummy.wav", str(out))
    assert result["transcript"] == "hello, how are you?"
    assert result["language"] == "en"
    assert result["reply"] == "I am doing well, thank you."
    assert result["out_wav"] == str(out)
    assert Path(out).exists()
    assert result["timings"]["total_s"] >= 0


def test_agent_handle_text_with_fakes(tmp_path):
    agent = VoiceAgent.__new__(VoiceAgent)
    agent.llm = FakeLLM()
    agent.lang = "en"
    agent._speakers = {"en": FakeSpeaker()}
    out = tmp_path / "reply.wav"
    result = agent.handle_text("hello", str(out))
    assert result["reply"] == "I am doing well, thank you."
    assert Path(out).exists()
