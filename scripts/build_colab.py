#!/usr/bin/env python3
"""
Build the self-contained Colab notebook (disscheck_colab.ipynb).

The standalone notebook embeds the ENTIRE disscheck package (plus the bundled
Marymount DSc handbook requirements) as a base64 zip inside its install cell,
so anyone with the .ipynb file can run a full review with NO git clone, NO
GitHub access, and no repo at all -- the notebook IS the distribution.

Re-run this script whenever the package changes:
    python scripts/build_colab.py
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
import tarfile
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "disscheck_colab.ipynb"

# The bundled handbook ships under this name inside the payload zip; the
# notebook's Step 4 dropdown points at it.
BUNDLED_HANDBOOK_SRC = REPO / "disscheck" / "defaults" / "marymount_dsc.requirements.json"
BUNDLED_HANDBOOK_DST = "bundled/marymount_dsc_handbook.requirements.json"

# Colab dependencies. Version floors mirror requirements.txt; openpyxl is a
# scripts-only dependency and is deliberately excluded.
PIP_DEPS = ("pymupdf>=1.24.0", "python-dotenv>=1.0.0", "openai>=1.0.0",
            "anthropic>=0.20.0", "google-genai>=1.0.0",
            "fonttools>=4.40.0", "pillow>=10.0.0")


def build_payload() -> str:
    """Pack the package (+ bundled handbook) as tar.xz, base85-encoded.

    The blob is stored in the NOTEBOOK METADATA, not in a cell: no notebook
    UI renders metadata, so the install cell stays human-readable while the
    notebook remains fully self-contained. tar.xz + base85 (vs zip + base64)
    keeps the file roughly a third smaller.
    """
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tf:
        for f in sorted((REPO / "disscheck").rglob("*")):
            if f.is_dir() or "__pycache__" in f.parts:
                continue
            if f.suffix not in (".py", ".json"):
                continue
            tf.add(f, f.relative_to(REPO).as_posix())
        tf.add(BUNDLED_HANDBOOK_SRC, BUNDLED_HANDBOOK_DST)
    return base64.b85encode(buf.getvalue()).decode("ascii")


def version_stamp() -> str:
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
        dirty = subprocess.run(
            ["git", "diff", "--quiet"], cwd=REPO).returncode != 0
        rev += "+local" if dirty else ""
    except Exception:
        rev = "unknown"
    return f"{rev} · packed {datetime.now():%Y-%m-%d}"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "outputs": [],
            "execution_count": None, "source": source.splitlines(keepends=True)}


def build_notebook(payload: str, variant: str = "standalone") -> dict:
    """Build one of the two notebook variants from the SAME cells.

    variant="standalone": the tool ships embedded in the notebook metadata.
    variant="git":        Step 1 pip-installs from GitHub instead (kept in
                          sync automatically because everything else here is
                          shared). The bundled-rubric option only exists in
                          the standalone payload, so the git variant offers
                          generic/upload only.
    """
    stamp = version_stamp()
    standalone = variant == "standalone"

    selfcontained_note = (
        f"**Self-contained:** the entire tool ships inside this notebook, stored invisibly in its metadata (build {stamp}) — no GitHub, no installs beyond pip dependencies."
        if standalone else
        f"**Straight from the repo:** this notebook installs disscheck from GitHub (build {stamp}).")

    cells = [
        md(f"""# 🎓 Can an LLM Judge Your Dissertation?

**disscheck** puts your dissertation in front of an LLM committee and gives you specific, page-referenced feedback: what is missing, where, and how to fix it.

Upload your paper **as it currently stands**. It runs three kinds of checks:

1. **📋 Handbook** — does it meet your university's requirements? *(optional — upload your handbook, or use the built-in rubric)*
2. **✍️ Writing quality** — grammar, structure, APA/formatting, and the other writing dimensions.
3. **🔬 Deep research** — is the contribution significant, and are there real problems underneath?

You get **three scores and a visual report card right here in the notebook** — the feedback is yours to take or leave. Edit your paper, re-upload, run again.

**Read it as feedback, not a grade.** In a study of 92 Marymount DSc dissertations reviewed by eight models, 20 of them also graded blind by a doctoral researcher, the models' feedback was usually judged worth acting on, but their scores did not track the expert's grades. The scores are useful for watching a draft improve between runs, not for predicting what a committee will decide.

**All you need:** an API key (a paid key is best for an unpublished draft: free tiers may use what you send to improve their products) · your PDF · optionally a handbook.

*disscheck is an independent project, not affiliated with or endorsed by Marymount University. Its Marymount rubric is one reading of the handbook.*

<details><summary>📖 <b>How it works under the hood</b> (click to expand)</summary>

```
 your PDF ──▶ ① Handbook compliance   every required section & element, chapter by chapter (~130 checks)
              ② Writing quality      grammar · citations · clarity · contradictions · terminology (per chapter)
              ③ Committee review     originality · methodology · command of literature · rigor (per chapter)
              ④ Defense readiness    the whole-document questions a committee actually decides on
              ⑤ Research rigor       statistics · validity · generalizability · feasibility
                        │
                        ▼
              🎯 THREE SCORES + report card + fix list
```

| Score | What it answers | How it's computed |
|---|---|---|
| **Compliance** | Does the draft meet the structural requirements? | mean over the handbook checks |
| **Quality** | Is the writing at doctoral standard? | mean over the writing dimensions |
| **Deep** | Is this sound, significant research? | average of the whole-document review (④+⑤) |

Each score gets a PASS / WARN / FAIL band and every failed check comes with a suggested action. The run also asks the questions a committee would (*would this pass a defense?*, *is it publishable?*); read those answers as a list of risks to address, not as a prediction.

{selfcontained_note} Works in Google Colab and local Jupyter (VS Code).

⏱️ On a billed key a full review takes about 13 minutes and $0.60 on Gemini 3.8 Flash (the default), 2 minutes and $0.15 on Flash-Lite, or 20 minutes and $1.80 on Pro (list prices, study medians). A free-tier key must pace itself and takes ~35–50 minutes on Flash-Lite.

🔒 **Privacy:** your paper's text goes to the LLM provider you pick — that's how the review works. On a free-tier Gemini key, Google may use what you send to improve its products; a billed key (or Vertex AI, see Tips) does not. The notebook stores nothing; PDF and key live only in your temporary session. Results are LLM judgments: treat them as a demanding pre-submission review, not an official verdict, and expect a few points of run-to-run variation.
</details>

---"""),
        md("## Step 1 · Unpack disscheck (no git needed)" if standalone
           else "## Step 1 · Install disscheck"),
        code(f"""#@title Run to unpack disscheck (~1 min) {{ display-mode: "form" }}
#@markdown Extracts the disscheck package that ships inside this notebook's metadata and installs its dependencies. Nothing is downloaded from GitHub.
import base64, glob, io, json, os, subprocess, sys, tarfile


def _find_payload():
    # In Colab, ask the frontend for this notebook's own JSON, metadata included.
    try:
        from google.colab import _message  # pyright: ignore[reportMissingImports]
        nb = _message.blocking_request("get_ipynb", request="", timeout_sec=60)["ipynb"]
        return nb["metadata"]["disscheck"]["payload"]
    except Exception:
        pass
    # Plain-Jupyter fallback: read the notebook file from disk instead.
    for path in glob.glob("*.ipynb") + glob.glob("**/*.ipynb", recursive=True):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)["metadata"]["disscheck"]["payload"]
        except Exception:
            continue
    raise RuntimeError("Embedded disscheck payload not found -- run this "
                       "notebook in Google Colab, unmodified.")


dest = "/content" if os.path.isdir("/content") else "."
blob = io.BytesIO(base64.b85decode(_find_payload()))
try:
    tarfile.open(fileobj=blob, mode="r:xz").extractall(dest, filter="data")
except TypeError:  # Python < 3.12: no extract filter
    blob.seek(0)
    tarfile.open(fileobj=blob, mode="r:xz").extractall(dest)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       *{list(PIP_DEPS)!r}])
sys.path.insert(0, dest)
import disscheck
print("\\n✅ disscheck unpacked (build {stamp}). On to Step 2.")""" if standalone else
             f"""#@title Run to install disscheck (~1 min) {{ display-mode: "form" }}
#@markdown Installs disscheck and its dependencies from GitHub (build {stamp}).
%pip install -q "git+https://github.com/aryehnewman/disscheck.git@severity-grading"
print("\\n✅ disscheck installed. On to Step 2.")"""),
        md("""## Step 2 · Your API key

Get a Gemini key at **https://aistudio.google.com/apikey** → run the cell → paste it. For an unpublished draft, turn on billing for the key first: free-tier prompts may be used to improve Google's products. *(Free tier? Tick `FREE_TIER_KEY` and pick `gemini-3.5-flash-lite`.)*

<details><summary>📖 <b>Models, other providers, free-tier limits</b></summary>

In the study, **Gemini 3.8 Flash** gave feedback as useful as Gemini 3.1 Pro at about a third of the cost, so it is the default. Pick in the cell's dropdowns (costs are list prices per full dissertation, from the study runs):

| Choice | Cost | Notes |
|---|---|---|
| `gemini-3.8-flash` *(default)* | ~$0.60 | feedback rated useful on 65% of papers |
| `gemini-3.1-pro-preview` | ~$1.80 | as useful as Flash (65%); not on the free tier |
| `gemini-3.5-flash-lite` | ~$0.15 | fits a free-tier daily quota, but caught few of the problems an expert found (16%) |
| `claude` (Opus 5.5) | ~$3.55 | the most useful feedback in the study (80%); set MODEL and use an Anthropic key |
| `chatgpt` (GPT-6.1 Sol) | ~$0.93 | useful on 60%; set MODEL and use an OpenAI key |

The notebook verifies your exact key + model combination before doing anything expensive. On a free-tier key, tick `FREE_TIER_KEY` so calls are paced under the per-minute limit; check your limits at https://aistudio.google.com/rate-limit.

**Tip:** store the key in Colab's 🔑 **Secrets** as `GOOGLE_API_KEY` (Notebook access on) and this cell finds it automatically — no pasting.
</details>"""),
        code("""#@title Set model + API key { display-mode: "form" }
MODEL = "gemini" #@param ["gemini", "claude", "chatgpt"]
#@markdown Billed key: keep the default. Free-tier key: pick `gemini-3.5-flash-lite` and tick FREE_TIER_KEY.
GEMINI_MODEL = "gemini-3.8-flash" #@param ["gemini-3.8-flash", "gemini-3.1-pro-preview", "gemini-3.5-flash-lite"]
FREE_TIER_KEY = False #@param {type:"boolean"}

import os
from getpass import getpass

ENV_KEY = {"gemini": "GOOGLE_API_KEY",
           "claude": "ANTHROPIC_API_KEY",
           "chatgpt": "OPENAI_API_KEY"}[MODEL]
if MODEL == "gemini":
    os.environ["DISSCHECK_MODEL_ID_GEMINI"] = GEMINI_MODEL
    # Free-tier keys allow ~10 requests/min: pace the ~200-call review to
    # glide under that instead of burning 429 retries. Billed keys = no throttle.
    os.environ["DISSCHECK_MIN_CALL_INTERVAL"] = "6.5" if FREE_TIER_KEY else "0"

# Use an already-set env var or a Colab Secret if present; otherwise prompt.
key = os.environ.get(ENV_KEY)
if not key:
    try:
        from google.colab import userdata  # pyright: ignore[reportMissingImports]
        key = userdata.get(ENV_KEY)
    except Exception:
        key = None
if not key:
    key = getpass(f"Paste your {ENV_KEY}, then press Enter — typing is hidden, so it will look blank: ")

os.environ[ENV_KEY] = key.strip()

# Live-check the key AGAINST THE CHOSEN MODEL with a tiny 1-token call, so a
# typo'd key or a free-tier-key + pro-model mismatch fails HERE with a clear
# fix instead of 20 minutes into the review.
try:
    if MODEL == "gemini":
        from google import genai
        # Keep the client referenced for the whole call: a throwaway temporary
        # can be garbage-collected mid-request, closing its HTTP session.
        _key_check_client = genai.Client(api_key=os.environ[ENV_KEY])
        _key_check_client.models.generate_content(
            model=GEMINI_MODEL, contents="ok", config={"max_output_tokens": 1})
        chosen = GEMINI_MODEL
    elif MODEL == "claude":
        import anthropic
        anthropic.Anthropic().models.list(limit=1)
        chosen = "claude"
    else:
        import openai
        openai.OpenAI().models.list()
        chosen = "chatgpt"
except Exception as e:
    msg = str(e)
    del os.environ[ENV_KEY]
    if MODEL == "gemini" and ("429" in msg or "quota" in msg.lower()) and "lite" not in GEMINI_MODEL:
        raise SystemExit(
            "❌ Your key looks like a FREE-TIER key, which cannot run a full review on "
            f"{GEMINI_MODEL}.\\n   Fix: enable billing on your Google AI key, or re-run this cell with "
            "GEMINI_MODEL set to 'gemini-3.5-flash-lite' and FREE_TIER_KEY ticked.")
    raise SystemExit(f"❌ Key check failed for {ENV_KEY} — paste it again. ({msg[:300]})")

print(f"✅ Key verified — model '{MODEL}' ({chosen}) is ready.")"""),
        md("""## Step 3 · Your dissertation (PDF)

Run the cell and pick your PDF. *(Running locally instead of Colab? It grabs a PDF sitting next to the notebook, or asks for a path.)*"""),
        code("""#@title Choose draft PDF { display-mode: "form" }
import os

try:
    from google.colab import files  # pyright: ignore[reportMissingImports]
    print("Choose your dissertation draft PDF…")
    uploaded = files.upload()
    assert uploaded, "No file selected — run this cell again and pick a PDF."
    draft_path = next(iter(uploaded))
except ImportError:                       # not on Colab — VS Code / Jupyter
    import glob
    pdfs = sorted(glob.glob("*.pdf"))
    if len(pdfs) == 1:
        draft_path = pdfs[0]
        print(f"Found one PDF next to the notebook: {draft_path}")
    else:
        if pdfs:
            print("PDFs here:", ", ".join(pdfs))
        draft_path = input("Path to your dissertation PDF: ").strip().strip('"')
    assert os.path.exists(draft_path), f"File not found: {draft_path}"

print(f"\\n✅ Draft ready: {draft_path}")"""),
        md("""## Step 4 · The rubric

**Default: the Marymount Cybersecurity DSc handbook** — bundled, nothing to upload. Just run the cell.

Other universities: pick `generic` (works for any dissertation) or `upload-pdf` to grade against your own handbook (parsed once with the LLM, ~a minute).""" if standalone else """## Step 4 · The rubric *(optional)*

**Default: the generic doctoral rubric** — just run the cell. Or pick `upload-pdf` to grade against your own university handbook (parsed once with the LLM, ~a minute)."""),
        code(("""#@title Pick rubric { display-mode: "form" }
RUBRIC = "marymount-dsc" #@param ["marymount-dsc", "generic", "upload-pdf"]
""" if standalone else """#@title Pick rubric { display-mode: "form" }
RUBRIC = "generic" #@param ["generic", "upload-pdf"]
""") + """
import os

handbook_path = None
if RUBRIC == "marymount-dsc":
    # `dest` is where Step 1 unpacked the payload (/content on Colab).
    handbook_path = os.path.join(
        globals().get("dest", "/content"),
        "bundled", "marymount_dsc_handbook.requirements.json")
    assert os.path.exists(handbook_path), "Run Step 1 first."
    print("✅ Using bundled Marymount DSc handbook requirements.")
elif RUBRIC == "upload-pdf":
    try:
        from google.colab import files  # pyright: ignore[reportMissingImports]
        print("Choose a handbook PDF…")
        hb = files.upload()
        handbook_path = next(iter(hb)) if hb else None
    except ImportError:                   # not on Colab — VS Code / Jupyter
        handbook_path = input("Path to your handbook PDF (blank = generic): ").strip().strip('"') or None
        if handbook_path:
            assert os.path.exists(handbook_path), f"File not found: {handbook_path}"
    print(f"\\n✅ Handbook: {handbook_path}" if handbook_path
          else "\\nℹ️ Nothing selected — falling back to the generic rubric.")
else:
    print("ℹ️ Using the generic doctoral rubric.")"""),
        md("""## Step 5 · Run it

Progress prints as it goes (⏳ lines just mean it's pacing itself under a free-tier rate limit). When it finishes, the **visual report card and the full written report appear right below this cell** — score tiles, a ✓/!/✗ square for every check (hover it), expandable fix lists per area, and the top things to fix first."""),
        code("""#@title Run the full review { display-mode: "form" }
from pathlib import Path
from disscheck import Config, Evaluator
from disscheck.reporting.dev_report import write_report
from disscheck.reporting.rating_sheet import write_rating_csv
from disscheck.reporting.html_report import render_dashboard_html
from IPython.display import HTML, Markdown, display

config = Config.from_env(model=MODEL)          # full paper · all checks
evaluator = Evaluator(config=config)

result, feedback_items, requirements = evaluator.run(
    draft_path, handbook_path=handbook_path,
)

# Save a readable Markdown report + a CSV of every check (opens directly in
# Excel / Google Sheets), then show the report inline.
report_path = Path(draft_path).stem + ".report.md"
csv_path = Path(draft_path).stem + ".results.csv"
write_report(result, feedback_items, report_path)
write_rating_csv(feedback_items, csv_path, include_pass=True)
print(f"\\n✅ Done. Report: {report_path} · CSV: {csv_path}\\n")

import pandas as pd
df = pd.read_csv(csv_path)
print(f"CSV preview — {len(df)} checks (full table in the downloaded file):")
display(df.head(25))

display(Markdown(Path(report_path).read_text(encoding="utf-8")))"""),
        md("""## Step 6 · Explore the trends

Re-runnable any time after Step 5 — the report card again, plus **trend views**: where the paper is strong vs weak by chapter and check type, and how all the check grades are distributed."""),
        code("""#@title Visualize results { display-mode: "form" }
from disscheck.reporting.html_report import render_dashboard_html, render_trends_html
from IPython.display import HTML, display

display(HTML(render_dashboard_html(result, feedback_items)))
display(HTML(render_trends_html(result, feedback_items)))"""),
        md("""## Step 7 · Download & iterate

- **`<your-paper>.report.md`** — the readable report, for editors/advisors.
- **`<your-paper>.results.csv`** — every check as a spreadsheet row; opens in Excel/Google Sheets.

**The loop:** edit your paper → re-run Step 3 with the new PDF → re-run Step 5. Compare report cards between drafts to watch the reds turn green."""),
        code("""#@title Download the report + CSV { display-mode: "form" }
#@markdown Nothing downloads unless you tick the box and run this cell.
DOWNLOAD_FILES = False #@param {type:"boolean"}

import os

if DOWNLOAD_FILES:
    try:
        from google.colab import files  # pyright: ignore[reportMissingImports]
        files.download(report_path)
        files.download(csv_path)
    except ImportError:                   # not on Colab — files are local
        print("Running locally — the files are already on your machine:")
        print("  ", os.path.abspath(report_path))
        print("  ", os.path.abspath(csv_path))
else:
    print("Your files are saved in this session:")
    print("  ", os.path.abspath(report_path))
    print("  ", os.path.abspath(csv_path))
    print("Tick DOWNLOAD_FILES above and re-run this cell to download them — "
          "or grab them from the 📁 Files sidebar on the left.")"""),
        md("""---
<details><summary>🛠️ <b>Tips & troubleshooting</b></summary>

- **Thin results / "no chapters"** — chapter detection looks for `Chapter N` headings (a trailing dash or colon is most reliable). Oddly formatted PDFs may need tweaking.
- **Model-not-available / permission errors** — override the default model ID **without editing code**; run this *before* Step 5 to point at a model your key can access:
  ```python
  import os
  os.environ["DISSCHECK_MODEL_ID_GEMINI"] = "gemini-3.1-pro-preview"  # ← any current Gemini model your key supports
  ```
- **Rate limits / very long papers** — if a huge paper hits your provider's rate limits mid-run, scope the run to specific chapters:
  ```python
  result, feedback_items, requirements = evaluator.run(draft_path, chapters=[1, 2, 3])
  ```
- **Free-tier daily quota** — a full review makes ~200 requests. On the free tier, `gemini-3.5-flash-lite` allows enough for a full run; the larger models allow far fewer, so a full review needs billing. If quota errors pile up mid-run, the day's allowance is spent — wait for the daily reset (midnight Pacific) and re-run.
- **Vertex AI key** (Google Cloud, starts with `AQ.`) — run this before Step 2, then paste the Vertex key as `GOOGLE_API_KEY`. Vertex does not use your prompts to improve Google's products:
  ```python
  import os
  os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "true"
  ```
- **Results vary run to run** — LLM judgments aren't deterministic. For anything high-stakes, run more than once or compare models, and treat the deep-review grades as a demanding target, not a pass/fail bar.
</details>"""),
    ]

    meta = {
        "colab": {"provenance": [], "collapsed_sections": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    }
    if standalone:
        # The embedded package. Metadata is never rendered by notebook
        # UIs, so this keeps the install cell readable; Colab and Jupyter
        # both preserve unknown notebook-level metadata across saves.
        meta["disscheck"] = {"payload": payload, "build": stamp}
    return {"nbformat": 4, "nbformat_minor": 0, "metadata": meta, "cells": cells}


def main():
    # ONE canonical notebook: the self-contained variant, under the name the
    # README badge points at. (A git-install variant can still be produced
    # with build_notebook(None, "git") if it is ever wanted again.)
    payload = build_payload()
    nb = build_notebook(payload, "standalone")
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"Wrote {OUT.name} ({OUT.stat().st_size / 1024:.0f} KB, "
          f"payload {len(payload) // 1024} KB base64)")


if __name__ == "__main__":
    main()
