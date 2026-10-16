"""Run the language-understanding comparison: rules vs trained models vs a local LLM.

    python experiments/language_comparison.py                 # rules + trained models
    python experiments/language_comparison.py --llm-only      # the LLM rows (slow on a CPU)

Every run goes through the full agent (experiments/e2e_harness.py) on the same
frozen prompt sets, cold policy, and writes one report per (suite, system) to
experiments/reports/, which the dashboard's Evaluation page reads.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASKS = PROJECT_ROOT / "experiments" / "tasks"
SUITES = {
    "set_3": ["--suite", "handwritten", "--tasks", str(TASKS / "handwritten_v3.json")],
    "set_1": ["--suite", "handwritten", "--tasks", str(TASKS / "handwritten.json")],
    "set_2": ["--suite", "handwritten", "--tasks", str(TASKS / "handwritten_v2.json")],
    "generated": ["--suite", "standard"],
}
SYSTEMS = {
    "rules": ["--language", "rules"],
    "model_baseline": ["--language", "model", "--nlu-model", "baseline"],
    "model": ["--language", "model", "--nlu-model", "minilm"],
    "hybrid": ["--language", "hybrid", "--nlu-model", "minilm"],
    "hybrid_math": ["--language", "hybrid", "--nlu-model", "minilm", "--math-model", "minilm"],
}
LLM_SYSTEM = ["--language", "rules", "--llm"]


def run(arguments: list, env: dict) -> None:
    # The generated suite keeps its warm phase (learning after 30 goals); hand-written sets are cold.
    phases = "both" if "standard" in arguments and "--llm" not in arguments else "cold"
    command = [sys.executable, str(PROJECT_ROOT / "experiments" / "e2e_harness.py"), "--phases", phases, *arguments]
    started = time.time()
    # The harness writes UTF-8 (LLM answers can hold any character); the console code page may not decode it.
    result = subprocess.run(command, env=env, capture_output=True, encoding="utf-8", errors="replace", check=False)
    summary = next(
        (line for line in result.stdout.splitlines() if line.startswith("cold")), result.stderr[-300:].strip()
    )
    print(f"  {' '.join(arguments)}\n    {summary}  ({time.time() - started:.0f}s)", flush=True)
    if result.returncode not in (0,):
        raise SystemExit(f"run failed: {' '.join(command)}\n{result.stderr[-2000:]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llm-only", action="store_true", help="only the LLM rows (needs DARKRAI_LLM_PROVIDER)")
    parser.add_argument("--suites", nargs="*", default=list(SUITES), choices=list(SUITES))
    args = parser.parse_args()
    env = {**os.environ, "PYTHONWARNINGS": "ignore", "PYTHONIOENCODING": "utf-8"}
    if args.llm_only:
        env.setdefault("DARKRAI_LLM_PROVIDER", "ollama")
        env.setdefault("DARKRAI_LLM_MODEL", "qwen2.5:7b-instruct")
        env.setdefault("DARKRAI_LLM_TIMEOUT_S", "600")
        for suite in args.suites:
            run([*SUITES[suite], *LLM_SYSTEM], env)
        return 0
    for suite in args.suites:
        for arguments in SYSTEMS.values():
            run([*SUITES[suite], *arguments], env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
