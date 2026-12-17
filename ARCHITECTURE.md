# Architecture

![Architecture diagram](figures/architecture.svg)

## Pipeline

```
audio file -> STT (faster-whisper) -> LLM (local) -> TTS (Piper) -> WAV
```

Each stage is a separate module with a small interface, so any stage can
be swapped (for example a larger Whisper model, or a different TTS voice)
without touching the others. The agent is language-aware: it transcribes
in the detected language and replies in the same language. The diagram
in `figures/architecture.svg` shows the live pipeline and the
round-trip evaluation loop side by side.

## Speech-to-text (`src/stt.py`)

faster-whisper, model `tiny` by default (75 MB, fast on CPU,
multilingual). `transcribe` returns the text, the detected language,
and the language probability. Beam size is 1 for speed; raise it for
accuracy. The model is downloaded once on first use and then runs fully
offline. faster-whisper needs `av==12.3.0`; av 19.0.2 breaks it, so the
pin is in `requirements.txt`.

## Language model (`src/llm.py`)

A small instruction-tuned model through transformers (default
Qwen2.5-0.5B-Instruct, float16, CPU). The system prompt asks for short
replies (one or two sentences) in the user's language, with no lists or
markdown, because a spoken reply should be brief. Generation is capped
at 80 tokens and is greedy (deterministic). Any causal LM on the
Hugging Face Hub can be used by passing its name. The LLM step needs
about 2 GB of free memory; it has not been run on the build machine,
where only about 260 MB was available (measured 9 Dec 2026).

## Text-to-speech (`src/tts.py`)

Piper, a fast neural TTS engine that runs on CPU. Voices are small ONNX
files. English uses `en_US-lessac-medium`, Urdu uses
`ur_PK-fasih-medium`. Synthesis writes a WAV file; playback is left to
the caller so the module works on headless machines. Voice files live
in `voices/` and are gitignored; download them from
`rhasspy/piper-voices` on Hugging Face (see the README Quickstart).

## Agent (`src/agent.py`)

`VoiceAgent` ties the stages together. `handle_audio` runs a full turn
(transcribe, reply, speak) and returns the transcript, the detected
language, the reply, the output WAV path, and the time each stage took.
`handle_text` skips STT for text-in, speech-out testing. Speakers are
cached per language. `scripts/talk.py` calls `handle_text`; pass
`--no-llm` to speak the input back without loading the LLM.

## Evaluation (`src/wer.py`, `scripts/run_evaluation.py`)

Round-trip word error rate. Piper speaks a known sentence, Whisper
transcribes the recording, and the WER is measured against the known
sentence. This tests STT on real audio without a microphone or a
recorded dataset. Sentences live in `data/sentences_en.txt` and
`data/sentences_ur.txt`, 20 per language, labelled by type (statement,
question, command, name, number). The measured run so far covers only
the first 3 sentences per language; the 20-sentence run has not been
executed yet. WER is the standard Levenshtein word error rate
(substitutions plus deletions plus insertions, divided by reference
words). The headline is the mean of the per-sentence WERs; the pooled
WER (total edits divided by total reference words) is reported
alongside it. The scorer normalises Urdu codepoints before comparing
(Arabic kaf and yeh mapped to the Urdu forms, tatweel and diacritics
removed) and splits on whitespace only, so punctuation attached to a
word counts as part of that word; see the README error analysis for
what that does to the Urdu numbers. Results are stored in
`results/results_en.json` and `results/results_ur.json`: English mean
WER 0.000 (pooled 0.000), Urdu mean WER 0.693 (pooled 0.688, 11 edits
over 16 reference words) for the 3-sentence pilot run. The figures in
`figures/` are regenerated from those files with
`scripts/plot_figures.py`.

## Documentation pass 17 Dec 2026
English WER 0.000, Urdu WER 0.693 raw / 0.543 punctuation stripped. Pushed 10 Dec 2026, no .onnx uploaded.
