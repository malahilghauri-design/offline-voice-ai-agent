"""Text-to-speech with Piper (local, offline, multilingual).

Piper is a fast neural TTS engine that runs on CPU. Voices are small
ONNX files downloaded once into a voices directory. English and Urdu
voices are supported. The synthesizer writes a WAV file; playback is
left to the caller so the module works on headless machines too.
"""
import os
import subprocess
import sys
from pathlib import Path

VOICES = {
    "en": "en_US-lessac-medium",
    "ur": "ur_PK-fasih-medium",
}


class Speaker:
    def __init__(self, voice=None, lang="en", voices_dir=None):
        self.voice = voice or VOICES.get(lang, VOICES["en"])
        self.lang = lang
        self.voices_dir = voices_dir or os.environ.get(
            "PIPER_VOICES_DIR", str(Path(__file__).resolve().parent.parent / "voices")
        )

    def synthesize(self, text, out_path):
        """Synthesize text to a WAV file. Returns the output path."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        site = subprocess.run(
            [sys.executable, "-m", "site", "--user-site"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if site:
            old_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = site + (":" + old_pp if old_pp else "")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "piper",
                "--model",
                self.voice,
                "--data-dir",
                self.voices_dir,
                "-f",
                str(out),
            ],
            input=text.encode("utf-8"),
            capture_output=True,
            timeout=180,
            env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"piper failed: {proc.stderr.decode(errors='replace')[:500]}"
            )
        return str(out)


def list_voices():
    return dict(VOICES)
