# Data

The evaluation sentences live here, one per line:

- `sentences_en.txt` - 20 English sentences
- `sentences_ur.txt` - 20 Urdu sentences

Lines starting with `#` are type labels (statement, question, command,
name, number), not sentences. `scripts/run_evaluation.py` reads these
files and skips the label lines. The first 3 sentences per language are
the original pilot set, kept first so the stored results in
`results/results_en.json` and `results/results_ur.json` remain a subset
of this set. The 20-sentence run has not been executed yet; the stored
results still cover only the first 3 sentences per language.

The measured results live in `results/results_en.json` and
`results/results_ur.json`.
