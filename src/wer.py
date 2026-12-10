"""Word error rate (WER) for STT evaluation.

WER definition. The headline number in this project is the mean
per-sentence WER: each sentence gets its own WER (edits divided by
that sentence's reference words) and the headline is the plain mean
of those per-sentence values. The pooled WER is different: total
edits over all sentences divided by total reference words. The two
differ when sentences have different lengths or error counts. For
the stored Urdu run the mean is 0.693 and the pooled WER is 0.688
(11 edits over 16 reference words). Both are reported by
scripts/run_evaluation.py so a reader recomputing from the edit
counts is not surprised.

Scoring. Before comparing, both strings are normalised: Unicode NFC,
then Arabic codepoints that look identical to Urdu ones are mapped
to the Urdu form (Arabic kaf to Urdu keheh, Arabic yeh and alef
maksura to Urdu yeh), tatweel and Arabic diacritics are removed.
Without this, Whisper outputting an Arabic variant of a letter the
reference writes in Urdu form would count as a substitution for a
word that sounds and looks the same. Punctuation is kept by default,
so the published numbers stay reproducible; pass
strip_punctuation=True to score speech errors only.
"""
import unicodedata

# Arabic codepoints mapped to the Urdu form of the same letter.
_CODEPOINT_MAP = str.maketrans(
    {
        "\u0643": "\u06a9",  # Arabic kaf -> Urdu keheh
        "\u064a": "\u06cc",  # Arabic yeh -> Urdu yeh
        "\u0649": "\u06cc",  # Alef maksura -> Urdu yeh
        "\u0640": "",  # Tatweel (stretch character) -> removed
    }
)

# Arabic diacritics (harakat) removed before comparison.
_DIACRITICS = "".join(chr(c) for c in range(0x064B, 0x0653)) + "\u0670"


def normalize_text(text):
    """Normalise text for comparison: NFC, Urdu codepoints, no diacritics."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_CODEPOINT_MAP)
    for mark in _DIACRITICS:
        text = text.replace(mark, "")
    return text


def _words(text, normalize=True, strip_punctuation=False):
    if normalize:
        text = normalize_text(text)
    if strip_punctuation:
        text = "".join(
            ch for ch in text if not unicodedata.category(ch).startswith("P")
        )
    return text.lower().split()


def _edit_count(ref_words, hyp_words):
    n, m = len(ref_words), len(hyp_words)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[n][m]


def edit_count(reference, hypothesis, normalize=True, strip_punctuation=False):
    """Return (edits, reference words) for one reference/hypothesis pair."""
    ref = _words(reference, normalize, strip_punctuation)
    hyp = _words(hypothesis, normalize, strip_punctuation)
    if not ref:
        return (0, 0) if not hyp else (len(hyp), 0)
    return _edit_count(ref, hyp), len(ref)


def wer(reference, hypothesis, normalize=True, strip_punctuation=False):
    """Word error rate: (substitutions + deletions + insertions) / reference words."""
    edits, n = edit_count(reference, hypothesis, normalize, strip_punctuation)
    if n == 0:
        return 0.0 if edits == 0 else 1.0
    return edits / n


def mean_wer(pairs, normalize=True, strip_punctuation=False):
    """Mean per-sentence WER over (reference, hypothesis) pairs.

    This is the headline number reported in the README.
    """
    values = [
        wer(ref, hyp, normalize, strip_punctuation) for ref, hyp in pairs
    ]
    return sum(values) / len(values) if values else 0.0


def pooled_wer(pairs, normalize=True, strip_punctuation=False):
    """Pooled WER: total edits over all pairs divided by total reference words."""
    edits = 0
    words = 0
    for ref, hyp in pairs:
        e, n = edit_count(ref, hyp, normalize, strip_punctuation)
        edits += e
        words += n
    return edits / words if words else 0.0
