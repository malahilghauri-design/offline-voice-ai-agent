"""Speech-to-text with faster-whisper (local, offline, multilingual).

Whisper tiny is the default: 75 MB, fast on CPU, and it handles both
English and Urdu. The model is downloaded once on first use and then runs
fully offline.
"""
import os


class Transcriber:
    def __init__(self, model_size="tiny", device="cpu", compute_type="int8"):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            model_size, device=device, compute_type=compute_type
        )

    def transcribe(self, audio_path, language=None):
        """Transcribe an audio file. Returns (text, language, probability).
        language: 'en', 'ur', or None for auto-detect."""
        segments, info = self.model.transcribe(
            audio_path, language=language, beam_size=1
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return text, info.language, info.language_probability


def transcribe_file(audio_path, model_size="tiny", language=None):
    t = Transcriber(model_size=model_size)
    return t.transcribe(audio_path, language=language)
