# Offline Voice AI Agent

A voice assistant that runs entirely on your own machine, in English
and Urdu. No audio or text ever leaves the device. Speech to text with
faster-whisper, replies from a small local language model, speech output
with Piper. It works from audio files, so no microphone is needed.

## Results at a glance

Round-trip evaluation: Piper speaks a known sentence, Whisper tiny
transcribes it, and the word error rate (WER) is measured against the
known sentence. The measured run below covers 3 sentences per
language, 16 reference words each. The evaluation set has since grown
to 20 sentences per language in `data/sentences_en.txt` and
`data/sentences_ur.txt`, but the 20-sentence run has not been executed
yet, so no number below comes from it.

| Language | Mean WER | Pooled WER | What happened |
|---|---|---|---|
| English | 0.000 | 0.000 | All 3 sentences transcribed exactly |
| Urdu | 0.693 | 0.688 | 11 edits over 16 words: compounds split, word endings dropped |

Mean WER is the headline: the mean of the per-sentence WERs.
Pooled WER is total edits divided by total reference words. They
differ slightly for Urdu because the sentences are not all the same
length and sentence 2 carries most of the errors; see
[Results](#results) for the exact split.

Same pipeline, same clean synthetic speech, and Urdu is far behind
English. That gap is the finding of this project. The full per-sentence
table and error analysis are in [Results](#results) below.

Status, stated plainly: the pipeline code is complete, tests pass
12/12, and the round-trip evaluation has been run for both languages
on the 3-sentence pilot set. The end-to-end LLM reply step has **not**
been run on this machine yet: it needs about 2 GB of free memory and
this machine had only about 260 MB available when checked on
9 Dec 2026. Run it on a laptop with 4 GB or more free. Nothing in
this README claims a run that did not happen.

## Comparison conditions

Question: how much of the measured word error rate is scoring method,
and how much is speech recognition? Measured 12 December 2026 with
`python3 scripts/run_comparison.py`, rescoring the stored round-trip
pairs: 3 English sentences and 3 Urdu sentences, 16 reference words
each, clean synthetic Piper speech transcribed by Whisper tiny. Full
data: `results/comparison.json`. Figure: `figures/comparison.png`.

| Language | Condition | Mean WER | Pooled WER | Exact sentences |
| --- | --- | --- | --- | --- |
| English | B0 raw, no normalisation | 0.000 | 0.000 | 3/3 |
| English | P1 shipped normalisation | 0.000 | 0.000 | 3/3 |
| English | P2 normalisation plus punctuation stripped | 0.000 | 0.000 | 3/3 |
| Urdu | B0 raw, no normalisation | 0.693 | 0.688 | 0/3 |
| Urdu | P1 shipped normalisation | 0.693 | 0.688 | 0/3 |
| Urdu | P2 normalisation plus punctuation stripped | 0.543 | 0.563 | 1/3 |

Honest reading: normalisation changes nothing on these pairs, and
stripping punctuation removes 2 of 11 Urdu edits. The remaining gap
is recognition error on synthetic speech, at this exact measured
scope of 3 sentences per language. Claims and evidence:
`docs/CLAIMS_LEDGER.md`. Reproduction steps: `REPRODUCIBILITY.md`.

## Quickstart

```bash
pip install -r requirements.txt
# On Debian/Ubuntu, Piper also needs espeak-ng:
sudo apt install espeak-ng
```

Download the two Piper voices (each voice is an `.onnx` file plus a
`.onnx.json` config, from `rhasspy/piper-voices` on Hugging Face).
The files are gitignored and are not in this repo.

```bash
mkdir -p voices
curl -L -o voices/en_US-lessac-medium.onnx https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
curl -L -o voices/en_US-lessac-medium.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
curl -L -o voices/ur_PK-fasih-medium.onnx https://huggingface.co/rhasspy/piper-voices/resolve/main/ur/ur_PK/fasih/medium/ur_PK-fasih-medium.onnx
curl -L -o voices/ur_PK-fasih-medium.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/ur/ur_PK/fasih/medium/ur_PK-fasih-medium.onnx.json
```

Hear it speak (echo mode, no LLM loaded, so it runs on low memory):

```bash
python -m scripts.talk --text "Hello, how are you?" --lang en --out results/reply.wav --no-llm
```

Full mode, with the local LLM replying (needs about 2 GB free memory):

```bash
python -m scripts.talk --text "Hello, how are you?" --lang en --out results/reply.wav
```

Reproduce the evaluation numbers:

```bash
python -m scripts.run_evaluation --lang en --out results/results_en.json
python -m scripts.run_evaluation --lang ur --out results/results_ur.json
```

Run the tests:

```bash
python -m pytest tests/ -q
```

## Motivation

Cloud voice assistants send your voice to a server. That costs privacy,
needs internet, and fails for languages the provider treats as an
afterthought. All three parts of a voice assistant now have small
offline versions: Whisper for transcription, a 0.5B instruction model
for replies, and Piper for speech. Put together, they fit on an
ordinary laptop. This project wires them into one pipeline and asks the
question most offline voice guides skip: does it actually work in Urdu
as well as in English?

## Related work and the gap

Whisper (Radford et al., 2023) showed that one model trained on 680,000
hours of weakly supervised audio can transcribe many languages with no
fine-tuning. faster-whisper reimplements it with CTranslate2 so it runs
fast on CPU with int8 quantization. Piper voices are VITS models
(Kim et al., 2021) exported to ONNX, so they synthesize speech on CPU
with no server. Qwen2.5 (Qwen Team, 2024) includes instruction models
as small as 0.5B parameters, small enough to run locally for short
replies. Each component is well documented on its own, and several
guides measure the stack's latency on a laptop in English. What is
missing is a bilingual evaluation: almost no offline voice project
tests Urdu end to end, and few measure speech to text word error rate
on both languages with the same pipeline. This project closes that gap
with a round-trip protocol that needs no microphone and no recorded
dataset: Piper speaks a known sentence, Whisper transcribes it, and the
error rate is reported per language.

## Method

![Architecture diagram](figures/architecture.svg)

One turn: an audio file goes to faster-whisper tiny (int8, beam size 1),
which returns the transcript, the detected language, and a language
probability. Qwen2.5-0.5B-Instruct replies in the detected language,
greedy decoding, at most 80 tokens, one or two short sentences. Piper
speaks the reply with the matching voice (`en_US-lessac-medium` for
English, `ur_PK-fasih-medium` for Urdu) and writes a WAV file. Each
stage is a separate module in `src/`, so any stage can be swapped
without touching the others. See [ARCHITECTURE.md](ARCHITECTURE.md)
for the per-module detail.

The evaluation loop is the second half of the diagram. It reuses the
same TTS and STT stages, so the measurement tests the real pipeline
instead of a separate test harness. WER is the standard Levenshtein
word error rate: substitutions plus deletions plus insertions, divided
by the number of reference words. The headline number is the mean of
the per-sentence WERs: each sentence gets its own WER and the headline
is the plain mean of those values. The pooled WER is also reported:
total edits over all sentences divided by total reference words. The
two differ when sentences have different lengths or error counts. For
the Urdu pilot run the mean is 0.693 and the pooled WER is 0.688
(11 edits over 16 reference words), because sentence 2, with only 5
reference words and 7 edits, weighs more in the mean than in the
pooled total. `src/wer.py` computes both, and
`scripts/run_evaluation.py` stores both in the results file. Before
comparing, the scorer normalises Urdu codepoints: Arabic kaf and yeh
are mapped to the Urdu forms, alef maksura to Urdu yeh, and tatweel
and Arabic diacritics are removed, so a word Whisper spells with an
Arabic-variant letter does not count as misheard. The scorer splits
on whitespace only, so punctuation attached to a word counts as part
of that word. That detail matters for the Urdu numbers below.

## Results

![WER per sentence, English vs Urdu](figures/wer_per_sentence.png)

### Per-sentence comparison

| # | Language | Reference | Hypothesis (what Whisper heard) | WER |
|---|---|---|---|---|
| 1 | English | The weather is pleasant today. | The weather is pleasant today. | 0.000 |
| 2 | English | What is the capital of France? | What is the capital of France? | 0.000 |
| 3 | English | Please turn off the lights. | Please turn off the lights. | 0.000 |
| 1 | Urdu | آج موسم اچھا ہے۔ | آج موسم اچھا ہے | 0.250 |
| 2 | Urdu | پاکستان کا دارالحکومت کونسا ہے؟ | او اکستان کا دارال حکمت کون سا ہے | 1.400 |
| 3 | Urdu | مہربانی کر کے بتی بند کر دیں۔ | مہربانی کر کے باتی بن کر دی۔ | 0.429 |

Mean WER: English 0.000, Urdu 0.693. Pooled WER: English 0.000,
Urdu 0.688 (11 edits over 16 reference words). Both languages have
16 reference words in total. WER can exceed 1.0 because insertions
count: Urdu sentence 2 has 7 edits over 5 reference words. Every
number above was recomputed from the stored reference and hypothesis
pairs in `results/results_en.json` and `results/results_ur.json`
using `src/wer.py`, and the stored values match exactly.

Urdu codepoint normalisation was added to the scorer on 9 Dec 2026
and the stored pairs were re-measured with it: the per-sentence WERs
are unchanged (0.250, 1.400, 0.429), so the mean stays 0.693 and the
pooled WER stays 0.688. That is expected: a scan of the stored pairs
found no Arabic-variant codepoints in them, every letter was already
in Urdu form. The fix protects future runs, where Whisper may output
an Arabic kaf or yeh, from counting a spelling variant as an error.

### Error analysis (Urdu)

![Urdu errors by type](figures/wer_error_breakdown.png)

The 11 Urdu edits fall into three clear groups:

1. **Words split in two: 6 edits.** Three compound words were heard as
   two words each, and each split costs 2 edits (one substitution plus
   one insertion). "پاکستان" became "او اکستان", "دارالحکومت" became
   "دارال حکمت", and "کونسا" became "کون سا". This is the dominant
   failure mode, and it is specific to Urdu: Whisper tiny does not
   segment Urdu compounds the way it segments English words.
2. **Word-final sounds lost or changed: 3 edits.** "بتی" became "باتی"
   (vowel change), "بند" became "بن" (final د dropped), and "دیں۔"
   became "دی۔" (final ں dropped). In all three cases the start of the
   word survives and the ending is lost or altered.
3. **Punctuation only: 2 edits.** "ہے۔" became "ہے" and "ہے؟" became
   "ہے". No speech was misheard in these two cases; the scorer counts
   them because punctuation stays attached to the word. Urdu sentence 1
   is otherwise perfect: all 4 words are correct and its whole WER of
   0.250 is this one punctuation difference.

A diagnostic check makes the point: scoring the same stored pairs with
punctuation stripped gives per-sentence Urdu WERs of 0.000, 1.200 and
0.429, mean 0.543 instead of 0.693. The headline number stays 0.693
because that is what the evaluation script produces, but about 0.15 of
it is punctuation scoring, not speech recognition. Future runs should
score with punctuation stripped, or strip it in `src/wer.py`.

## Discussion

The gap is a recognition gap, not a synthesis gap. Piper's speech is
clean and identical in structure for both languages, and English comes
back perfect, so the Urdu errors come from Whisper tiny, not from bad
audio. The pattern of the errors points the same way: splits and lost
word endings are what a small multilingual model does on a language
with less training data and different word structure, not random noise.
The practical fix is a larger Whisper model (base or small) and a beam
size above 1, both one-line changes in `src/stt.py`. A second fix costs
nothing: strip punctuation before scoring, so the metric measures
speech errors instead of punctuation. Neither fix needs new data, which
is why the round-trip protocol is useful: the same twenty sentences can
be re-run after each change and the numbers compared directly.

## Limitations

- **Small measured test set.** The measured numbers come from the
  3-sentence pilot run, 16 words each, and the comparison in
  `results/comparison.json` rescoring those stored pairs. The
  sentence files in `data/` hold a larger labelled set. The numbers
  describe the measured sentences at that exact scope, not speech
  in general.
- **Clean synthetic speech only.** Piper's output has no background
  noise, no accent variation, and no microphone. Real microphone speech
  will score worse, for both languages.
- **LLM reply step measured scope.** The full turn (STT plus LLM
  plus TTS) needs about 2 GB of free memory, and only about 260 MB
  was available when checked on 9 Dec 2026. The measured scope of
  this project is the STT round trip, the scoring comparison, the
  TTS output and the code path tested with stand-ins in `tests/`.
  No real LLM reply recording is claimed.
- **No latency numbers.** `src/agent.py` records per-stage timings.
  This README reports no latency figure, because no timed
  end-to-end run is part of the measured results.
- **Tiny models throughout.** Whisper tiny, a 0.5B LLM, and medium
  Piper voices were chosen to fit on a laptop. Every result here is a
  result for that size class, not for the best available models.

## What changed on 9 Dec 2026

- The scorer (`src/wer.py`) now normalises Urdu codepoints before
  comparing and reports both the mean per-sentence WER and the pooled
  WER, with a `strip_punctuation` option. Re-measuring the stored
  pairs changed nothing: Urdu mean 0.693, pooled 0.688, because the
  stored pairs contain no Arabic-variant codepoints.
- The evaluation set grew from 3 to 20 sentences per language and
  moved out of code into `data/sentences_en.txt` and
  `data/sentences_ur.txt`, labelled by type. The 20-sentence run has
  not been executed yet; the stored results still cover the first 3
  sentences per language.
- Tests grew from 7 to 12, covering normalisation, punctuation
  stripping, mean vs pooled WER, and the sentence files.
- The LLM reply step was **not** run: the machine had only about
  260 MB of memory available (checked 9 Dec 2026, 12:03 PKT) against
  the roughly 2 GB the step needs, and neither faster-whisper nor
  the LLM libraries are installed here. Running the 20-sentence
  evaluation and the LLM turn both need a machine with more free
  memory.

## Future work

1. Run the 20-sentence evaluation set (already written, in
   `data/sentences_en.txt` and `data/sentences_ur.txt`) on a machine
   with enough free memory, and report WER with punctuation
   stripped alongside the headline number.
2. Re-run the round trip with Whisper base and small and compare the
   Urdu mean WER against tiny's 0.693 on the same sentences.
3. Run the full LLM turn on a laptop with 4 GB or more free memory and
   record the reply quality and per-stage timings.
4. Add real microphone input and a noisy-condition test, so the numbers
   cover speech as it is actually used.
5. Try beam size 5 for Urdu transcription and measure whether the
   compound splits decrease.

## Reproducibility

- **Versions:** the pinned environment is in `requirements.txt`
  (Python 3.12, faster-whisper 1.1.1, piper-tts 1.3.0, transformers
  4.46.3, torch 2.15.0). Note that the environment on this machine now
  has faster-whisper 1.2.1 and piper-tts 1.9.0 installed, so a re-run
  here may differ slightly from the stored numbers.
- **av pin:** faster-whisper needs `av==12.3.0`. Version 19.0.2 breaks
  it, so the pin is in `requirements.txt` (added in the Dec 2026 audit).
- **Determinism:** no random seed is set anywhere, because there is
  almost nothing random to seed. Whisper runs with beam size 1, the LLM
  decodes greedily (`do_sample=False`), and Piper is deterministic for
  the same input. Re-runs should match, apart from version differences.
- **What was and was not run here:** the stored results files were
  produced by earlier runs of `scripts/run_evaluation.py`. The
  evaluation itself was **not** re-run here (the machine had about
  250 MB of memory available) and the LLM step was **not** attempted.
  The numbers were verified instead by recomputing WER from the stored
  reference and hypothesis pairs with `src/wer.py`: every stored
  per-sentence WER and both means match exactly, and the pooled WER
  is 0.688 for Urdu and 0.000 for English. The unit tests were run
  in a clean virtual environment with only pytest 9.2.0 installed
  and passed 12/12 on 9 Dec 2026, which confirms the tests need no
  torch. The figures were regenerated from the stored files with
  `python -m scripts.plot_figures` and the new files were byte-identical
  to the ones in the repo.
- **Hardware not recorded:** the machine that produced the stored
  results was not recorded alongside them. That is a gap: future runs
  should record CPU, RAM, and free memory with the results, as
  `CONTRIBUTING.md` asks.

## Structure

- `src/stt.py` - speech to text with faster-whisper (multilingual, tiny by default)
- `src/llm.py` - local LLM replies, short answers, same language as the user
- `src/tts.py` - speech output with Piper (English and Urdu voices)
- `src/agent.py` - the pipeline: audio to STT to LLM to TTS to WAV, with per-stage timings
- `src/wer.py` - word error rate for STT evaluation
- `scripts/talk.py` - text-in, speech-out CLI (`--no-llm` speaks the input back)
- `scripts/run_evaluation.py` - round-trip WER evaluation
- `scripts/plot_figures.py` - regenerates the figures from `results/*.json`
- `data/README.md` - note explaining the folder, and the 20
  evaluation sentences per language in `data/sentences_en.txt` and
  `data/sentences_ur.txt`
- `figures/` - architecture diagram and evaluation plots
- `results/` - stored evaluation output (`results_en.json`, `results_ur.json`)

## References

1. Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., and
   Sutskever, I. (2023). Robust Speech Recognition via Large-Scale Weak
   Supervision. Proceedings of the 40th International Conference on
   Machine Learning (ICML). arXiv:2212.04356.
   https://arxiv.org/abs/2212.04356
2. Qwen Team (2024). Qwen2.5 Technical Report. arXiv:2412.15115.
   https://arxiv.org/abs/2412.15115 (Authors: An Yang et al., Qwen
   Team, Alibaba. The 0.5B-Instruct model card is at
   https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
3. Kim, J., Kong, J., and Son, J. (2021). Conditional Variational
   Autoencoder with Adversarial Learning for End-to-End Text-to-Speech
   (VITS). Proceedings of the 38th International Conference on Machine
   Learning (ICML), PMLR 139. arXiv:2106.06103.
   https://arxiv.org/abs/2106.06103 (Piper voices are VITS models.)
4. Hansen, M. Piper: A fast, local neural text to speech system.
   Rhasspy project. https://github.com/rhasspy/piper (Software; no
   peer-reviewed paper. Voices used here come from
   https://huggingface.co/rhasspy/piper-voices)
5. SYSTRAN. faster-whisper: Faster Whisper transcription with
   CTranslate2. https://github.com/SYSTRAN/faster-whisper (Software.)
