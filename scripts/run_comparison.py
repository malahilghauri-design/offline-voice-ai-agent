"""Compare WER scoring methods on the stored round-trip pairs.

Scope, stated exactly: the 3 stored English pairs and 3 stored Urdu
pairs in results/results_en.json and results/results_ur.json, from
clean synthetic Piper speech transcribed by Whisper tiny. This script
rescores those stored reference and hypothesis pairs; it does not
record new audio. Conditions:
  B0 raw words, no normalisation, punctuation kept
  P1 shipped scorer: Unicode and codepoint normalisation,
     punctuation kept
  P2 shipped scorer plus punctuation stripped

Writes results/comparison.json and figures/comparison.png.
Run: python3 scripts/run_comparison.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.wer import edit_count, mean_wer, pooled_wer  # noqa: E402

CONDITIONS = [
    ("B0 raw, no normalisation", {"normalize": False}),
    ("P1 shipped normalisation", {"normalize": True}),
    ("P2 normalisation plus punctuation stripped",
     {"normalize": True, "strip_punctuation": True}),
]


def main():
    rows = []
    for lang, filename in [("English", "results_en.json"),
                           ("Urdu", "results_ur.json")]:
        with open(os.path.join(ROOT, "results", filename),
                  encoding="utf-8") as f:
            data = json.load(f)
        pairs = [(r["reference"], r["hypothesis"]) for r in data["rows"]]
        for name, kwargs in CONDITIONS:
            edits = sum(edit_count(ref, hyp, **kwargs)[0]
                        for ref, hyp in pairs)
            words = sum(edit_count(ref, hyp, **kwargs)[1]
                        for ref, hyp in pairs)
            exact = sum(1 for ref, hyp in pairs
                        if edit_count(ref, hyp, **kwargs)[0] == 0)
            rows.append({
                "language": lang, "condition": name,
                "sentences": len(pairs), "reference_words": words,
                "edits": edits,
                "mean_wer": round(mean_wer(pairs, **kwargs), 4),
                "pooled_wer": round(pooled_wer(pairs, **kwargs), 4),
                "exact_match_sentences": exact,
                "sentence_accuracy": round(exact / len(pairs), 4),
            })
    result = {"scope": "3 stored synthetic-speech pairs per language, "
              "16 reference words each, Whisper tiny hypotheses",
              "conditions": rows}
    with open(os.path.join(ROOT, "results", "comparison.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, lang in enumerate(["English", "Urdu"]):
        vals = [r["mean_wer"] for r in rows if r["language"] == lang]
        ax.bar([j + (i - 0.5) * 0.35 for j in range(3)], vals,
               width=0.35, label=lang)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["B0 raw", "P1 shipped", "P2 plus punctuation"])
    ax.set_ylabel("Mean WER, lower is better")
    ax.set_title("WER scoring comparison, 3 stored pairs per language")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "comparison.png"), dpi=150)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
