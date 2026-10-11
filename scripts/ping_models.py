#!/usr/bin/env python3
"""
One tiny call per model: confirms each API key, model ID and request shape
works before a run spends real money. Costs well under a cent per model.

Prints, per model: the exact model ID, OK/FAIL, latency, tokens, cost, and the
API's error text on failure. Exit code 1 if any pinged model failed.

Usage:
  python scripts/ping_models.py                       # every model with a key set
  python scripts/ping_models.py claude fable gemini   # just these
  python scripts/ping_models.py claude --effort low   # with an effort setting
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from disscheck.config import Config, get_available_providers
from disscheck.checkers.base import parse_json_response
from disscheck.checkers.llm_provider import LLMProvider

SYSTEM = "You are a connectivity check. Reply with JSON only."
USER = 'Return exactly this JSON object and nothing else: {"ok": true}'


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ping each model once.")
    ap.add_argument("models", nargs="*", help="Registry keys (default: all with a key set).")
    ap.add_argument("--effort", default=None, help="Effort for effort-knob models.")
    args = ap.parse_args(argv)

    available = get_available_providers()
    keys = args.models or [k for k, ok in available.items() if ok]
    if not keys:
        print("No model has an API key set. Add keys to .env and retry.")
        return 1

    failures = 0
    print(f"{'model':<14} {'model id':<28} {'result':<6} {'secs':>5} "
          f"{'in':>6} {'out':>6} {'cost $':>8}")
    for key in keys:
        cfg = Config.from_env(model=key, effort=args.effort)
        spec = cfg.models.get(key)
        if spec is None:
            print(f"{key:<14} {'(not in registry)':<28} FAIL")
            failures += 1
            continue
        if not available.get(key):
            print(f"{key:<14} {spec.model_id:<28} SKIP   (no {spec.env_key} set)")
            continue
        try:
            prov = LLMProvider(key, cfg)
        except ValueError as e:              # effort the model can't take
            print(f"{key:<14} {spec.model_id:<28} FAIL   {e}")
            failures += 1
            continue
        t0 = time.monotonic()
        text = prov.complete(SYSTEM, USER, temperature=0.1, max_tokens=200)
        secs = time.monotonic() - t0
        st = prov.stats
        parsed = parse_json_response(text) if text else None
        ok = isinstance(parsed, dict) and parsed.get("ok") is True
        cost = st.cost_usd()
        print(f"{key:<14} {spec.model_id:<28} {'OK' if ok else 'FAIL':<6} {secs:5.1f} "
              f"{st.input_tokens:6d} {st.output_tokens:6d} "
              f"{(f'{cost:.4f}' if cost is not None else 'n/a'):>8}")
        if not ok:
            failures += 1
            if st.error_samples:
                print(f"{'':<14} error: {st.error_samples[-1]}")
            elif st.refusals:
                print(f"{'':<14} refused")
            else:
                print(f"{'':<14} unexpected reply: {(text or '')[:200]!r}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
