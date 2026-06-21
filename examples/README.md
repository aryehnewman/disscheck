# Examples

## Sample handbook

`Cybersecurity DSc Student Handbook Fall 2025.pdf` is the Marymount University
D.Sc. handbook used by the original project. It is included as a realistic sample
for parsing and regression. (It is third-party material; remove it before making
a public repository if redistribution is a concern.)

### Parse it into a reusable rubric

```bash
disscheck SOME_DRAFT.pdf --handbook "examples/Cybersecurity DSc Student Handbook Fall 2025.pdf"
```

The first run parses the handbook with an LLM and writes a cache next to the PDF:
`examples/Cybersecurity DSc Student Handbook Fall 2025.requirements.json`. That JSON
is a fully editable rubric you can commit, hand-tune, and reuse with `--handbook <that>.json`
(no re-parsing, no API cost).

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
