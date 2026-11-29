---
name: dissertation-review
description: Review a doctoral dissertation (or a full draft) the way a committee member would, and return specific, prioritized feedback - each problem with where it is, the evidence, and a fix. Use when someone asks for feedback on a dissertation PDF. Can also check it against the program's handbook when the user supplies one. Gives feedback, not a grade.
---

# Dissertation review

Reviews one dissertation PDF and writes a feedback report. It runs in the user's own Claude session, so there
is no API bill, but a full review reads the whole dissertation and uses a lot of the user's plan (roughly
200k-1M tokens).

**Why feedback and not a grade:** in the disscheck study (20 Marymount DSc dissertations, graded blind by a
doctoral researcher), LLM reviewers' feedback was usually judged useful, but their grades did not track the
expert's grades. Give a score only if the user explicitly asks, and repeat that warning when you do.

**Privacy:** the dissertation text is sent to Anthropic under the user's own account. Say so once before starting
if the user hasn't acknowledged it, especially for unpublished drafts.

**Not official:** disscheck is an independent project, not affiliated with or endorsed by Marymount University.
A handbook check (reviewer C) is one reading of the handbook the user supplies, not the program's own checklist.

## Step 1: prepare the text

```
python <this skill's folder>/scripts/prepare.py "<dissertation.pdf>" "<work folder>"
```

This writes `full.txt` (the whole text with `[page N]` markers), `ch1.txt` ... `ch5.txt` when chapters are found,
and `chapters.json` (chapter page ranges and split warnings). If it reports a TEXT LAYER PROBLEM, tell the user
the PDF's text can't be read reliably and stop. If Python or PyMuPDF is unavailable, read the PDF directly.

If the user also gave you their program's handbook, run the same script on it with `<work folder>/handbook` as the
output folder. Use only its `full.txt`, and ignore any chapter split messages: they are about dissertations.

## Step 2: run the reviewers

Run the reviewers below. If you can launch subagents, run them in parallel, giving each only its brief and the
path of the file(s) it needs; otherwise run them one after another yourself. The default review is A + B; add C
when the user supplies their program's handbook and wants handbook compliance or the full review. No handbook's
rules ship with this skill, so without a handbook skip C and say so; do not guess a program's rules.

- **A. Committee reviewer** (brief A) reads `full.txt`.
- **B. Consistency auditor** (brief B) reads `full.txt`.
- **C. Handbook checker** (brief C) reads the chapter files and the handbook's `full.txt`.

Every finding uses this format, one per line:
`severity (fatal / major / minor) | where (chapter, page) | finding | evidence (short quote or the numbers) | fix`

## Step 3: verify before reporting

For every fatal or major finding, open the cited page in `full.txt` and confirm the evidence is really there.
Drop or downgrade anything you cannot confirm. Reviewers do misread, and PDF extraction can garble tables, so a
finding that rests on a table should say so.

## Step 4: write the report

Write `<work folder>/review.md` and show the user a short summary:

1. **In brief:** three sentences: what the dissertation does, its biggest strength, its biggest weakness.
2. **Problems that put the dissertation at risk** (fatal, then major), each with where, evidence and fix.
3. **Consistency problems** (numbers, dates, sample sizes, quotes, citations) from reviewer B.
4. **Handbook items missing or incomplete** (only if C ran), by chapter.
5. **Smaller issues**, grouped (writing, formatting, citations).
6. **What this review is not:** a grade, or a prediction of the committee's decision.

Frame every problem as distance from an explicit standard (the handbook, the dissertation's own research
questions and design), not as a judgment of the student or of whether a committee should approve it.

---

## Brief A: committee reviewer

You are an independent reviewer reading ONE doctoral dissertation the way a dissertation committee member would.
The full text, with [page N] markers, is in: `<full.txt path>`.
Read ONLY that file, from start to finish (use offset/limit to page through it; you may skim the references and
appendices). Do not use the web.

Weigh what a committee would: the problem and its significance, the contribution, the literature, whether the
method can answer the research questions, the analysis and results, validity, and the writing. Then reply in
exactly this format:

```
GRADE: <integer 0-100, for calibration only: 70+ PASS, 60-69 WARN (passes with revisions), below 60 FAIL>
VERDICT: <PASS|WARN|FAIL>
READ: <rough % of the text you actually read>
BIGGEST STRENGTH: <one line>
BIGGEST WEAKNESS: <one line>
FINDINGS:
<up to 12 lines in the finding format, most severe first>
```

## Brief B: consistency auditor

You are checking ONE dissertation for internal consistency, not judging its quality. The full text, with
[page N] markers, is in: `<full.txt path>`. Read ONLY that file. Look for, and report with page numbers:

- sample sizes, response counts, percentages and totals that disagree between the abstract, method, results
  and tables, or percentages that don't follow from their counts;
- research questions or hypotheses worded differently in different chapters, or hypotheses declared supported
  without the test the method promised;
- a method chapter that describes one design while the results use another (e.g. "secondary data only" but
  interview transcripts in the analysis), and IRB or consent details that conflict with the data collected;
- dates that conflict (IRB approval, data collection, publication window);
- quotes attributed to different participants that are near-identical;
- in-text citations missing from the reference list, and cited sources that plainly don't support the claim;
- placeholders left in ("(YEAR)", "reference needed", "Error! Bookmark not defined").

Reply with up to 15 findings in the finding format, most severe first. Report only what you can point to.

## Brief C: handbook checker

You are checking ONE dissertation against its program's handbook. The handbook text, with [page N] markers, is in
`<handbook full.txt path>`. The dissertation's chapters are in `ch1.txt` ... `ch5.txt`.

First read the handbook and list what it requires the dissertation to contain, grouped by chapter and section: one
line per requirement, with a short name, the requirement in your own words, any stated length (pages or words) and
the handbook page it comes from. List only what the handbook states; add nothing of your own. Leave out program
logistics (deadlines, forms, committee procedures).

Then, for each chapter, check each of its requirements against that chapter's text. Report only requirements that
are missing or only partly met, in the finding format (severity minor unless the missing item undermines the study,
e.g. research questions never stated), with the handbook page in the evidence. End with one line per chapter:
met / partly / missing counts.
