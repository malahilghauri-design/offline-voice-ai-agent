# Contributing

This is a student research project. Contributions are welcome if they keep
the project honest and reproducible.

- Keep the code short and readable. No extra layers, no unused helpers.
- Every number in the README must come from a run of
  `python -m scripts.run_evaluation`. Never write a number before you
  have measured it.
- Add a test for any new behaviour in `tests/`. Run
  `python -m pytest tests/ -q` before submitting.
- If you add a language, a voice, or a model, cite the source in the
  README and note the change.
- Do not add em dashes or en dashes to user-facing text.
- Do not claim the pipeline runs on a machine where it has not been run.
  Record the hardware and the free memory alongside any latency or WER
  number.
