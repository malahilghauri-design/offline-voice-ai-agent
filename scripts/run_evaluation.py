"""Round-trip STT evaluation.

Piper speaks a known sentence, faster-whisper transcribes the recording,
and the word error rate is measured. This tests the STT stage on real
audio without needing a microphone or a recorded dataset.

Sentences live in data/sentences_en.txt and data/sentences_ur.txt,
20 per language, one per line. Lines starting with # are type labels.
The first 3 sentences per language are the original pilot set, so the
stored results in results/results_en.json and results/results_ur.json
remain a subset of this set.

Two WER numbers are reported. The headline mean WER is the mean of
the per-sentence WERs. The pooled WER is total edits divided by
total reference words. See src/wer.py for the definitions.

Usage:
    python -m scripts.run_evaluation --lang en
    python -m scripts.run_evaluation --lang ur
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.stt import Transcriber
from src.tts import Speaker
from src.wer import mean_wer, pooled_wer, wer

ROOT = Path(__file__).resolve().parent.parent


def load_sentences(lang):
    path = ROOT / "data" / f"sentences_{lang}.txt"
    sentences = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                sentences.append(line)
    return sentences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=["en", "ur"])
    ap.add_argument("--stt-model", default="tiny")
    ap.add_argument("--out", default="results/results.json")
    args = ap.parse_args()
    speaker = Speaker(lang=args.lang)
    transcriber = Transcriber(model_size=args.stt_model)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for i, sentence in enumerate(load_sentences(args.lang)):
            wav = str(Path(td) / f"test_{i}.wav")
            speaker.synthesize(sentence, wav)
            text, lang, prob = transcriber.transcribe(wav, language=args.lang)
            w = wer(sentence, text)
            rows.append(
                {
                    "reference": sentence,
                    "hypothesis": text,
                    "detected_language": lang,
                    "wer": round(w, 3),
                }
            )
            print(f"ref: {sentence}")
            print(f"hyp: {text} (WER {w:.3f})")
    pairs = [(r["reference"], r["hypothesis"]) for r in rows]
    mean = mean_wer(pairs)
    pooled = pooled_wer(pairs)
    results = {
        "language": args.lang,
        "stt_model": args.stt_model,
        "n": len(rows),
        "mean_wer": round(mean, 3),
        "pooled_wer": round(pooled, 3),
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Mean WER ({args.lang}): {mean:.3f}")
    print(f"Pooled WER ({args.lang}): {pooled:.3f}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
