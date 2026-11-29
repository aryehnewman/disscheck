# Contributing

Bug reports and pull requests are welcome. For anything larger than a small fix, open an issue first so the approach can be agreed before you write it.

## Setup

```bash
git clone https://github.com/aryehnewman/disscheck.git
cd disscheck
pip install -e ".[dev]"
pytest -q
```

The tests make no network calls and need no API key. `tests/test_corpus_parsing.py` only runs when `DISSCHECK_CORPUS` points at a folder of PDFs.

## What must not be committed

- **Dissertations, handbooks, or anything parsed from them.** That includes PDFs, extracted text, and `*.requirements.json` rubrics built from a university's handbook. They belong to their authors and institutions. `.gitignore` already excludes the usual locations; do not force-add them.
- **Model outputs or human grades for real dissertations.** Reports and rating sheets quote the papers they review.
- **API keys.** Keep them in `.env`, which is ignored.

Use made-up text in tests and examples, not passages from a real dissertation.

## Files under the study freeze

`docs/FREEZE.md` lists the files that determine a score (prompts, rubric, scoring, model registry) with their fingerprints. Changing one makes `python scripts/freeze_manifest.py --check` fail, which is expected: say so in the pull request, because results from before and after the change are no longer comparable.

## Generated files

- `disscheck_colab.ipynb` is built by `python scripts/build_colab.py`. Rebuild it when the package changes; do not edit it by hand.
- `analysis/study_analysis.ipynb` is built by `python analysis/build_notebook.py`. Edit the builder, then rebuild.
