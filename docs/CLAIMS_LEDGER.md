# Claims Ledger: Offline Voice AI Agent

Measured scope: 3 stored sentences per language, 16 reference words
each, clean synthetic Piper speech, Whisper tiny transcription.
Comparison rescoring run 12 December 2026.

| Claim | Evidence | Status |
| --- | --- | --- |
| English mean WER 0.000, pooled 0.000, exact 3/3 | `results/results_en.json`, `results/comparison.json` | supported at measured scope |
| Urdu mean WER 0.693, pooled 0.688, 11 edits over 16 words | `results/results_ur.json`, `results/comparison.json` | supported at measured scope |
| Raw scoring and shipped normalisation give identical WER on these pairs | `results/comparison.json` | supported |
| Stripping punctuation lowers Urdu mean WER to 0.543, pooled 0.563 | `results/comparison.json` | supported |
| Test suite passes 12 tests | local run 12 December 2026 | supported |
| Accuracy on real microphone speech or other speakers | no such recording measured | not claimed |
| End-to-end latency | no timed end-to-end run recorded | not claimed |
