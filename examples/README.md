# Examples

## Your own handbook

Point `--handbook` at your university's handbook PDF:

```bash
disscheck SOME_DRAFT.pdf --handbook path/to/handbook.pdf
```

The first run parses the handbook with an LLM and writes a cache next to the PDF:
`path/to/handbook.requirements.json`. That JSON is a fully editable rubric you can
hand-tune and reuse with `--handbook <that>.json` (no re-parsing, no API cost).

## Built-in Marymount rubric

`--handbook marymount-dsc` uses the requirements parsed from the Marymount University
Cybersecurity D.Sc. handbook (Fall 2025), shipped as
`disscheck/defaults/marymount_dsc.requirements.json`. Only the parsed requirements are
included, not the handbook itself.

## Generic rubric (no handbook)

When you omit `--handbook`, the tool uses the bundled generic doctoral rubric at
`disscheck/defaults/generic_dissertation.requirements.json`. Copy and edit it to make
your own house rubric.

## Batch evaluation over a corpus

`scripts/batch_eval.py` runs the tool over a folder of dissertation PDFs and writes a
per-paper JSON result plus a combined rating sheet — the data pipeline for a human-rating
study of feedback quality:

```bash
python scripts/batch_eval.py /path/to/dissertations -o results/ --model gemini
# add --handbook handbook.pdf to score against a specific handbook
```
