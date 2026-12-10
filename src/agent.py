"""Voice agent: listen, think, speak.

Pipeline: audio file -> STT (faster-whisper) -> LLM (local) -> TTS (Piper)
-> WAV file. The agent is language-aware: it transcribes in the detected
language and replies in the same language.

The agent works on audio files (no microphone needed), so it runs on a
headless machine and is easy to test.
"""
import time

from .llm import LocalLLM
from .stt import Transcriber
from .tts import Speaker, VOICES


class VoiceAgent:
    def __init__(self, stt_model="tiny", llm_model=None, lang="en"):
        self.transcriber = Transcriber(model_size=stt_model)
        self.llm = LocalLLM(llm_model) if llm_model else None
        self.lang = lang
        self._speakers = {}

    def _speaker_for(self, lang):
        if lang not in self._speakers:
            self._speakers[lang] = Speaker(lang=lang)
        return self._speakers[lang]

    def handle_audio(self, audio_path, out_wav):
        """Full turn: transcribe, reply, speak. Returns a result dict with
        timings for each stage."""
        t0 = time.time()
        text, lang, lang_prob = self.transcriber.transcribe(audio_path)
        t_stt = time.time() - t0
        if not text:
            return {
                "transcript": "",
                "language": lang,
                "reply": "",
                "out_wav": None,
                "timings": {"stt_s": round(t_stt, 2)},
            }
        t0 = time.time()
        if self.llm is not None:
            reply = self.llm.reply(text)
        else:
            reply = text
        t_llm = time.time() - t0
        lang = lang if lang in VOICES else "en"
        t0 = time.time()
        self._speaker_for(lang).synthesize(reply, out_wav)
        t_tts = time.time() - t0
        return {
            "transcript": text,
            "language": lang,
            "language_probability": round(lang_prob, 3),
            "reply": reply,
            "out_wav": out_wav,
            "timings": {
                "stt_s": round(t_stt, 2),
                "llm_s": round(t_llm, 2),
                "tts_s": round(t_tts, 2),
                "total_s": round(t_stt + t_llm + t_tts, 2),
            },
        }

    def handle_text(self, text, out_wav, lang=None):
        """Text-in, speech-out. Useful for testing the LLM and TTS without
        a microphone or audio file."""
        lang = lang or self.lang
        t0 = time.time()
        if self.llm is not None:
            reply = self.llm.reply(text)
        else:
            reply = text
        t_llm = time.time() - t0
        t0 = time.time()
        self._speaker_for(lang if lang in VOICES else "en").synthesize(reply, out_wav)
        t_tts = time.time() - t0
        return {
            "reply": reply,
            "out_wav": out_wav,
            "timings": {
                "llm_s": round(t_llm, 2),
                "tts_s": round(t_tts, 2),
            },
        }
