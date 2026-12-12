"""Run the landing evaluation once per AI model, with flags from a JSON file.

    python scripts/run_models.py                          # config/model_runs.json
    python scripts/run_models.py config/other_runs.json

The JSON file (see config/model_runs.json):

    {
      "models": ["gemma4:e4b", "llava-llama3:8b"],    Ollama models, run in order
      "batch_size": 10,                               scenes per model (-n)
      "flags": {"flaw": "random", "seed": 1, ...},    evaluate_llm_landing.py flags,
                                                      without the leading "--":
                                                      true -> the bare flag,
                                                      false/null -> left out,
                                                      anything else -> --flag value
      "ai_config": {"host": ..., "options": ...}      optional: AI pilot settings for
                                                      every model (default: those in
                                                      config/ai_pilot.json)
    }

Each model is one run of scripts/evaluate_llm_landing.py --pilot ai, in its
own process (its output shown as it runs), so each is its own log batch (logs/batch_<id>/). With a fixed
"seed" every model is given the same scenes. Flying needs Blocks running
(scripts/start_blocks_windows.sh --fixed-view); with "no-airsim" or
"decisions-only" set it does not. A model that fails (not installed, no
vision, Ollama down) is reported and the next one runs. A summary table
ends the run.
"""

import glob
import json
import os
import subprocess
import sys
import tempfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVALUATE = os.path.join(ROOT, "scripts", "evaluate_llm_landing.py")
DEFAULT_RUNS = os.path.join(ROOT, "config", "model_runs.json")
DEFAULT_AI_CONFIG = os.path.join(ROOT, "config", "ai_pilot.json")
LOG_DIR = os.path.join(ROOT, "logs")
# Set by this script for every model, so not allowed in "flags".
RESERVED = {"pilot", "ai-config", "n"}


def flag_args(flags):
    args = []
    for name, value in flags.items():
        name = name.lstrip("-")
        if name in RESERVED:
            sys.exit(f"flag {name!r} is set by this script; remove it from \"flags\"")
        if value is True:
            args.append(f"--{name}")
        elif value not in (False, None):
            args += [f"--{name}", str(value)]
    return args


def installed_models(host):
    """Names of the models Ollama has, or None if it cannot be reached."""
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=10) as r:
            return {m["name"] for m in json.load(r)["models"]}
    except OSError:
        return None


def batch_summary(batch_dir):
    """(wrong choices, decisions) logged in a batch folder."""
    wrong = total = 0
    with open(os.path.join(batch_dir, "logs.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            total += 1
            wrong += r["chosen"] != r["optimal"]
    return wrong, total


def main():
    runs_path = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RUNS)
    with open(runs_path) as f:
        runs = json.load(f)
    models = runs["models"]
    size = int(runs.get("batch_size", 5))
    extra = flag_args(runs.get("flags", {}))
    with open(DEFAULT_AI_CONFIG) as f:
        base = json.load(f)
    base.update(runs.get("ai_config", {}))

    have = installed_models(base.get("host", "http://localhost:11434"))
    if have is None:
        sys.exit(f"Ollama is not reachable at {base.get('host')}; start it first")

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, model in enumerate(models, 1):
            print(f"\n=== [{i}/{len(models)}] {model}: {size} scenes {' '.join(extra)}", flush=True)
            if model not in have and f"{model}:latest" not in have:
                print(f"not installed in Ollama (ollama pull {model}); skipped")
                results.append((model, None, "not installed"))
                continue
            config = os.path.join(tmp, f"ai_pilot_{i}.json")
            with open(config, "w") as f:
                json.dump({**base, "model": model}, f)
            cmd = [sys.executable, EVALUATE, "--pilot", "ai", "--ai-config", config,
                   "-n", str(size), *extra]
            # The run's batch is the batch folder it creates (found this way
            # even if the run stops early).
            before = set(glob.glob(os.path.join(LOG_DIR, "batch_*")))
            code = subprocess.run(cmd, cwd=ROOT).returncode
            new = sorted(set(glob.glob(os.path.join(LOG_DIR, "batch_*"))) - before)
            batch = new[0] if new else None
            if batch is None:
                results.append((model, None, f"failed (exit code {code}), nothing logged"))
                continue
            wrong, total = batch_summary(batch)
            status = f"{wrong}/{total} wrong" + ("" if code == 0 else f", stopped early (exit code {code})")
            results.append((model, os.path.relpath(batch, ROOT), status))

    print(f"\n=== summary ({os.path.relpath(runs_path, ROOT)})")
    width = max(len(m) for m in models)
    for model, batch, status in results:
        print(f"  {model:{width}s}  {batch or '-':20s}  {status}")


if __name__ == "__main__":
    main()
