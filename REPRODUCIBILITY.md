# Reproducibility: Offline Voice AI Agent

- Python 3.12.3 on the measurement machine, 12 December 2026.
- Dependencies are pinned in `requirements.txt` and
  `requirements-dev.txt`, including faster-whisper 1.1.1 and
  piper-tts 1.3.0.
- Stored measured pairs: `results/results_en.json` and
  `results/results_ur.json`, 3 sentences and 16 reference words per
  language, Whisper tiny, clean synthetic Piper speech.
- Scoring comparison: `python3 scripts/run_comparison.py`, writes
  `results/comparison.json` and `figures/comparison.png`. This
  rescores stored pairs and records no new audio.
- Round-trip evaluation code: `scripts/run_evaluation.py`, sentence
  files in `data/`. Voice model files are downloaded separately as
  documented in the README quickstart and are not committed.
- Tests: `python3 -m pytest tests/ -q`, 12 passed on
  12 December 2026.
