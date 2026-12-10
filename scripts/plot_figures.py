"""Plot evaluation figures from the real results files.

Reads results/results_en.json and results/results_ur.json and writes:
    figures/wer_per_sentence.png
    figures/wer_error_breakdown.png
No numbers are typed in by hand except the error taxonomy counts, which
were counted from the stored Urdu reference and hypothesis pairs:
11 edits in total: 3 words split in two (6 edits), 3 final sounds lost
or changed (3 edits), 2 punctuation-only differences (2 edits).
Run: python -m scripts.plot_figures
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
BLUE = "#2f6690"
ORANGE = "#c1662e"
GREY = "#5a6b7a"
LIGHT_GRID = "#d9e2ea"


def load(lang):
    with open(ROOT / "results" / f"results_{lang}.json", encoding="utf-8") as f:
        return json.load(f)


def style(ax):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(colors="#1a2e3d", labelsize=10)
    ax.yaxis.grid(True, color=LIGHT_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_per_sentence(en, ur):
    n = len(en["rows"])
    labels = [f"Sentence {i + 1}" for i in range(n)]
    en_wer = [r["wer"] for r in en["rows"]]
    ur_wer = [r["wer"] for r in ur["rows"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = range(len(labels))
    w = 0.36
    ax.bar([i - w / 2 for i in x], en_wer, w, label="English", color=BLUE)
    ax.bar([i + w / 2 for i in x], ur_wer, w, label="Urdu", color=ORANGE)
    for i, v in enumerate(en_wer):
        ax.text(i - w / 2, v + 0.05, f"{v:.3f}", ha="center", fontsize=10)
    for i, v in enumerate(ur_wer):
        ax.text(i + w / 2, v + 0.05, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Word error rate (WER)")
    ax.set_ylim(0, 1.65)
    ax.set_title(
        "Round-trip WER per sentence: English vs Urdu\n"
        f"Mean WER: English {en['mean_wer']:.3f}, Urdu {ur['mean_wer']:.3f} "
        f"({n} sentences each, Whisper tiny)",
        fontsize=11,
        color="#1a2e3d",
    )
    ax.legend(frameon=False, fontsize=10)
    style(ax)
    fig.tight_layout()
    out = ROOT / "figures" / "wer_per_sentence.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_error_breakdown():
    categories = [
        "Word split in two",
        "Final sound lost or changed",
        "Punctuation only",
    ]
    counts = [6, 3, 2]
    notes = ["3 words, 2 edits each", "3 words, 1 edit each", "2 words, 1 edit each"]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    y = range(len(categories))
    ax.barh(list(y), counts, height=0.55, color=[ORANGE, BLUE, GREY])
    for i, (c, n) in enumerate(zip(counts, notes)):
        ax.text(c + 0.15, i, f"{c} edits ({n})", va="center", fontsize=10)
    ax.set_yticks(list(y))
    ax.set_yticklabels(categories)
    ax.invert_yaxis()
    ax.set_xlabel("Edits in the Urdu round-trip output (11 edits, 16 reference words)")
    ax.set_xlim(0, 11.5)
    ax.set_title(
        "Urdu round-trip errors by type",
        fontsize=11,
        color="#1a2e3d",
    )
    style(ax)
    ax.xaxis.grid(True, color=LIGHT_GRID, linewidth=0.8)
    ax.yaxis.grid(False)
    fig.tight_layout()
    out = ROOT / "figures" / "wer_error_breakdown.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    (ROOT / "figures").mkdir(exist_ok=True)
    en = load("en")
    ur = load("ur")
    plot_per_sentence(en, ur)
    plot_error_breakdown()


if __name__ == "__main__":
    main()
