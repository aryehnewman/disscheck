# Code freeze: `study-freeze-2026-10-11b`

Frozen 2026-10-11. Results from runs on this tag are comparable;
any change to a file below means a new freeze. Every eval JSON records the git
commit it ran on (`run_info.git_commit`); verify a checkout with
`python scripts/freeze_manifest.py --check`.

## Source fingerprints (SHA-256, LF line endings)

| file | sha256 |
|---|---|
| `disscheck/checkers/quality.py` | `cb87385b3e87526b9037f4ca013694d82209f9bdbb629a0f895077297dc0aae1` |
| `disscheck/checkers/dynamic_checker.py` | `d5c4822dc39a35869b43503e34fccd10c337146838fafee1578d588ef8b4b3ff` |
| `disscheck/checkers/handbook_parser.py` | `301ee3a5b888e30bbdc25905087cf5e65c48d3e71a18554b0bc69b19da931da3` |
| `disscheck/checkers/base.py` | `c65a3fc9549cec7e944c5f95e8e12dfd9a4a39f4c7429f6030f33115f24e014b` |
| `disscheck/checkers/text_repair.py` | `a98346607098483ec939445f3b25a547dea2198f001d36e8a5b781901d4cbbdf` |
| `disscheck/checkers/scoring.py` | `160b53b567876f954a75fef5c2c0e234a48548e40a8f8da582d0cdd2657661e0` |
| `disscheck/checkers/severity.py` | `1db7207bb4c5ba1c6777b15a832e0c4e89cddd35408537d9cfe8677ad382fa37` |
| `disscheck/checkers/llm_provider.py` | `40db5bbd19e30aca24ce42270e07103bc1abbe1eaccc3a6f45e1c242d37daa40` |
| `disscheck/config.py` | `9acbeb18bbef9df082768175b12ed187da20a9eb5a51a847e2d7236e4f825599` |
| `disscheck/defaults/generic_dissertation.requirements.json` | `26da71a884c04308ec4a1a73b3f32b02c50f11e9d42d8d4f1610990646babb6d` |
| `disscheck/defaults/marymount_dsc.requirements.json` | `8a470a4f913b4c0276cab636348230432d1e504740cef21918629cf0074018de` |

## Model registry

| key | provider | model id | reasoning control | sends temperature | $ in / out per 1M |
|---|---|---|---|---|---|
| `fable` | anthropic | `claude-fable-5-1` | adaptive | no | 10 / 50 |
| `claude` | anthropic | `claude-opus-5-5` | adaptive | no | 4 / 20 |
| `sonnet` | anthropic | `claude-sonnet-5-5` | adaptive | no | 2 / 10 |
| `haiku` | anthropic | `claude-haiku-4-5-20251001` | budget | no | 1 / 5 |
| `gemini` | google | `gemini-3.1-pro-preview` | vendor default | yes | 2 / 12 |
| `gemini-flash` | google | `gemini-3.8-flash` | vendor default | yes | 0.75 / 3.75 |
| `gemini-flash-lite` | google | `gemini-3.5-flash-lite` | vendor default | yes | 0.3 / 2.5 |
| `gpt-astra` | openai | `gpt-6-astra` | reasoning_effort | no | 10 / 50 |
| `chatgpt` | openai | `gpt-6.1-sol` | reasoning_effort | no | 2 / 10 |
| `grok` | openai | `grok-4.7` | vendor default | yes | 2 / 6 |
| `deepseek` | openai | `deepseek-v4-pro` | vendor default | yes | n/a |
| `qwen` | openai | `qwen3.8-max` | vendor default | yes | 2 / 6 |
| `glm` | openai | `glm-4.6` | vendor default | yes | n/a |
| `kimi` | openai | `kimi-k3` | reasoning_effort | no | 3 / 15 |

## Scoring configuration (defaults)

- aggregation `B`, deep score `wholedoc_mean`
- verdict bands: FAIL < 60 · WARN 60-69 · PASS >= 70
- soundness worst-N 5; soundness gates off
- axis weights soundness 0.5 · significance 0.3 · craft 0.2
- words per page 250; max section chars 30000
- effort: vendor default unless set per run (recorded in `run_info.effort`)
