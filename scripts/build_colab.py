#!/usr/bin/env python3
"""
Build the self-contained Colab notebook (disscheck_colab_standalone.ipynb).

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
OUT = REPO / "disscheck_colab_standalone.ipynb"

# The bundled handbook ships under this name inside the payload zip; the
# notebook's Step 4 dropdown points at it.
BUNDLED_HANDBOOK_SRC = (REPO / "examples" /
                        "Cybersecurity DSc Student Handbook Fall 2025.requirements.json")
BUNDLED_HANDBOOK_DST = "bundled/marymount_dsc_handbook.requirements.json"

# Colab dependencies. Version floors mirror requirements.txt; openpyxl is a
# scripts-only dependency and is deliberately excluded.
PIP_DEPS = ("pymupdf>=1.24.0", "python-dotenv>=1.0.0", "openai>=1.0.0",
            "anthropic>=0.20.0", "google-generativeai>=0.5.0")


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
        f"**Straight from the repo:** this notebook installs disscheck from GitHub (build {stamp}). Prefer a zero-install copy you can hand to anyone? Use `disscheck_colab_standalone.ipynb`, which ships the whole tool inside the notebook file.")

    cells = [
        md(f"""# 📄 disscheck — a full committee-style review of your dissertation, in ~20 minutes

Upload your dissertation draft (PDF) and disscheck reads it the way a committee does — **~200 individual checks across five review passes** — then hands you three scores and a prioritized fix list.

### What it actually does

```
 your PDF ──▶ ① Handbook compliance   every required section & element, chapter by chapter (~130 checks)
              ② Writing quality      grammar · citations · clarity · contradictions · terminology (per chapter)
              ③ Committee review     originality · methodology · command of literature · rigor (per chapter)
              ④ Defense readiness    the whole-document questions a committee actually decides on:
                                     research gap · contribution · coherence · evidence · rival explanations ·
                                     practical utility · durability · can others build on it?
              ⑤ Research rigor       statistics · internal & construct validity · generalizability · feasibility
                        │
                        ▼
              🎯 THREE SCORES + fix list + report
```

### What you get

| Score | What it answers | How it's computed |
|---|---|---|
| **Compliance** | Does the draft meet your university's structural requirements? | mean over the handbook checks |
| **Quality** | Is the writing at doctoral standard? | mean over the writing dimensions |
| **Deep** | Is this sound, significant research? | **average of the whole-document review** (passes ④+⑤) |

Each score gets a **PASS / WARN / FAIL** band, every failed check comes with a concrete suggested action, and the run ends with verdict-level calls a committee would make: *would this pass a defense?*, *is it publishable?*, and *does it demonstrate independent research capability?* Results are shown inline and saved as a **Markdown report** and a **CSV** (one row per check — opens in Excel/Google Sheets).

{selfcontained_note} Works in **Google Colab** and in a **local Jupyter kernel** (e.g. VS Code); the upload/download steps adapt automatically.

### What you need
1. **Your dissertation draft as a PDF** — compile LaTeX/Word to PDF first.
2. **One LLM API key** — a **free Google Gemini key** works (Step 2 walks you through it, ~1 minute).

### How to run
Run each cell top to bottom with ▶ or `Shift+Enter`. A **complete free review** (gemini-3.5-flash-lite) takes **~35–50 minutes** — the notebook paces itself under the free-tier rate limit; a billed key on the pro model takes ~15–25 minutes. The default `gemini-3.7-flash` gives the best free quality but its 20-requests/day cap only covers a **sample** (roughly one section's checks) — switch to flash-lite for the whole paper. Progress prints as it goes, so you can watch it read.

> **Privacy:** your paper's text is sent to the LLM provider you pick (Google / OpenAI / Anthropic) — that's how the review works. This notebook itself stores nothing; your PDF and key live only in your temporary session and are discarded when it closes. Results are graded by an LLM: treat them as a demanding pre-submission review, not an official verdict, and expect a few points of run-to-run variation.

---"""),
        md("## Step 1 · Unpack disscheck (no git needed)" if standalone
           else "## Step 1 · Install disscheck"),
        code(f"""#@title Run to unpack disscheck (~1 min) {{ display-mode: "form" }}
#@markdown Extracts the disscheck package that ships inside this notebook's metadata and installs its dependencies. Nothing is downloaded from GitHub.
import base64, glob, io, json, os, subprocess, sys, tarfile


def _find_payload():
    # In Colab, ask the frontend for this notebook's own JSON, metadata included.
    try:
        from google.colab import _message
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
        md("""## Step 2 · Choose a model and set your API key

Pick **one** provider and paste its key — you only need one.

| Model | Get a key | Notes |
|-------|-----------|-------|
| `gemini` *(default)* | https://aistudio.google.com/apikey | **Free — no credit card needed** |
| `claude` | https://console.anthropic.com/settings/keys | Paid |
| `chatgpt` | https://platform.openai.com/api-keys | Paid |

**Free keys work** — pick the Gemini variant that matches what you need (limits below are the Gemini free tier; check yours at https://aistudio.google.com/rate-limit):

| Gemini model | Free-tier limits | Good for |
|---|---|---|
| `gemini-3.7-flash` *(default)* | 5/min · **20/day** | best free quality — a **sample review** (the free daily cap covers ~20 checks, not the full ~200) |
| `gemini-3.5-flash-lite` | 15/min · **500/day** | a **complete free review** of a full dissertation |
| `gemini-3.1-pro-preview` | ⛔ not on free tier (0/day) | the strongest reviews — needs a key with **billing enabled** |

The notebook paces its calls to your model's per-minute limit automatically. The cell below live-tests your exact key + model combination, so a mismatch fails right here with the fix — not 20 minutes into the review.

### 🔑 Getting a free Google Gemini key (~1 minute)

1. Open **https://aistudio.google.com/apikey** and sign in with any Google account (a plain Gmail is fine).
2. Click **“Create API key”**. If it asks for a project, choose **“Create API key in new project.”**
3. A key starting with `AIza…` appears — click **copy**. That's it: the free tier needs **no credit card and no billing setup**.
4. Run the cell below and **paste the key when prompted** (input is hidden, and the key is never saved in the notebook).

> **Tip — skip the paste next time:** in Colab's left sidebar click the **🔑 Secrets** icon → **Add new secret** → name it `GOOGLE_API_KEY`, paste the key as the value, and switch **Notebook access** on. The cell below finds it automatically. (Same idea for `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`.)

> **Note:** the free Gemini tier has rate limits — fine for one paper at a time; a full review just takes a bit longer if it has to wait out a limit."""),
        code("""#@title Set model + API key { display-mode: "form" }
MODEL = "gemini" #@param ["gemini", "claude", "chatgpt"]
#@markdown For Gemini — free tier: `3.7-flash` = best quality but ~20 checks/day (sample) · `3.5-flash-lite` = full review free · `3.1-pro` = best, billed keys only
GEMINI_MODEL = "gemini-3.7-flash" #@param ["gemini-3.7-flash", "gemini-3.5-flash-lite", "gemini-3.1-pro-preview"]

import os
from getpass import getpass

ENV_KEY = {"gemini": "GOOGLE_API_KEY",
           "claude": "ANTHROPIC_API_KEY",
           "chatgpt": "OPENAI_API_KEY"}[MODEL]
if MODEL == "gemini":
    os.environ["DISSCHECK_MODEL_ID_GEMINI"] = GEMINI_MODEL
    # Free-tier keys allow ~10 requests/min: pace the ~200-call review to
    # glide under that instead of burning 429 retries. Paid pro = no throttle.
    os.environ["DISSCHECK_MIN_CALL_INTERVAL"] = "6.5" if "flash" in GEMINI_MODEL else "0"

# Use an already-set env var or a Colab Secret if present; otherwise prompt.
key = os.environ.get(ENV_KEY)
if not key:
    try:
        from google.colab import userdata
        key = userdata.get(ENV_KEY)
    except Exception:
        key = None
if not key:
    key = getpass(f"Paste your {ENV_KEY} (input hidden): ")

os.environ[ENV_KEY] = key.strip()

# Live-check the key AGAINST THE CHOSEN MODEL with a tiny 1-token call, so a
# typo'd key or a free-tier-key + pro-model mismatch fails HERE with a clear
# fix instead of 20 minutes into the review.
try:
    if MODEL == "gemini":
        import google.generativeai as genai
        genai.configure(api_key=os.environ[ENV_KEY])
        genai.GenerativeModel(GEMINI_MODEL).generate_content(
            "ok", generation_config={"max_output_tokens": 1})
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
    if MODEL == "gemini" and ("429" in msg or "quota" in msg.lower()) and "pro" in GEMINI_MODEL:
        raise SystemExit(
            "❌ Your key looks like a FREE-TIER key, which cannot use "
            f"{GEMINI_MODEL}.\\n   Fix: re-run this cell with GEMINI_MODEL set to "
            "'gemini-3.5-flash-lite' (free, full review), or enable billing on your Google AI key.")
    raise SystemExit(f"❌ Key check failed for {ENV_KEY} — paste it again. ({msg[:300]})")

print(f"✅ Key verified — model '{MODEL}' ({chosen}) is ready.")"""),
        md("""## Step 3 · Choose your dissertation draft (PDF)

On **Colab** this opens an upload dialog. Running locally (**VS Code / Jupyter**), it picks up a PDF sitting next to the notebook, or asks you for a path."""),
        code("""#@title Choose draft PDF { display-mode: "form" }
import os

try:
    from google.colab import files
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
        md("""## Step 4 · Choose the rubric

- **generic** — the built-in generic doctoral rubric (Introduction → Literature Review → Methodology → Results → Discussion). Works for any dissertation.
- **marymount-dsc** — the bundled Marymount University Cybersecurity DSc handbook requirements (already parsed; no upload, no extra LLM cost).
- **upload-pdf** — upload your own university handbook PDF; disscheck parses it with the LLM the first time (an extra minute or so).""" if standalone else """## Step 4 · Choose the rubric

- **generic** — the built-in generic doctoral rubric (Introduction → Literature Review → Methodology → Results → Discussion). Works for any dissertation.
- **upload-pdf** — upload your own university handbook PDF; disscheck parses it with the LLM the first time (an extra minute or so)."""),
        code(("""#@title Pick rubric { display-mode: "form" }
RUBRIC = "generic" #@param ["generic", "marymount-dsc", "upload-pdf"]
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
        from google.colab import files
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
        md("""## Step 5 · Run the full review

This runs the complete pipeline on your **whole paper**: per-chapter compliance, general quality (grammar, citations, clarity, style), the **committee-chair review**, the **whole-document defense-readiness and rigor reviews** (research gap, contribution, rival explanations, practical utility, durability, independent-research capability, …), and scoring into three verdicts.

⏱️ Expect ~40–60 minutes on a free-tier key (paced under the rate limit; ⏳ lines are normal) or ~15–25 minutes on a billed pro key — progress prints as it goes. When it finishes, the report is rendered right below and also saved to a Markdown (`.md`) file you can download in Step 6."""),
        code("""#@title Run the full review { display-mode: "form" }
from pathlib import Path
from disscheck import Config, Evaluator
from disscheck.reporting.dev_report import write_report
from disscheck.reporting.rating_sheet import write_rating_csv
from IPython.display import Markdown, display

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
        md("""## Step 6 · *(Optional)* Download the results

Two files, same content in two shapes:

- **`<your-paper>.report.md`** — the readable report shown above, for editors/advisors.
- **`<your-paper>.results.csv`** — every check as one spreadsheet row (chapter, check, status, grade, feedback, suggested action). Opens directly in **Excel or Google Sheets** — sort by grade, filter to FAILs, or share with anyone."""),
        code("""#@title (Optional) Download the report + CSV { display-mode: "form" }
try:
    from google.colab import files
    files.download(report_path)
    files.download(csv_path)
except ImportError:                       # not on Colab — files are local
    import os
    print("Running locally — the files are already on your machine:")
    print("  ", os.path.abspath(report_path))
    print("  ", os.path.abspath(csv_path))"""),
        md("""---
## Tips & troubleshooting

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
- **Free-tier daily quota** — a full review makes ~200 requests. On the free tier, `gemini-3.5-flash-lite` allows 500/day (a full run fits); `gemini-3.7-flash` allows only 20/day (sample only). If quota errors pile up mid-run, the day's allowance is spent — wait for the daily reset (midnight Pacific) or use a second free key, and re-run.
- **Results vary run to run** — LLM judgments aren't deterministic. For anything high-stakes, run more than once or compare models, and treat the deep-review grades as a demanding target, not a pass/fail bar."""),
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
    payload = build_payload()
    nb = build_notebook(payload, "standalone")
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"Wrote {OUT.name} ({OUT.stat().st_size / 1024:.0f} KB, "
          f"payload {len(payload) // 1024} KB base64)")
    git_out = REPO / "disscheck_colab.ipynb"
    nb_git = build_notebook(None, "git")
    git_out.write_text(json.dumps(nb_git, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    print(f"Wrote {git_out.name} ({git_out.stat().st_size / 1024:.0f} KB, git-install variant)")


if __name__ == "__main__":
    main()
