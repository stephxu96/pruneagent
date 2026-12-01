"""Memory and tokens/s for every method of the final 1.7B run on a fresh Colab T4 (task 4.5).

    scripts/colab_job.sh pa-t4-finalspeed T4 scripts/colab_final_speed.py results/final_speed/colab_t4.json

PLAN and PREFIX pick the run: the 20% run used the defaults (plans/final_agent_qwen3-1.7b.json, no prefix); the 10%
run uses plans/final_agent_qwen3-1.7b_10pct.json with prefix "10pct" (result: results/final_speed/colab_t4_10pct.json).

Clones `main` (BRANCH below), installs the locked project, rebuilds the data cache and checks it against the
committed manifest, then runs scripts/final_speed_session.sh t4 cuda (device test, then the original model, the
agent's model and Baseline: FLAP at the same size, twice each; pruning scores are computed on the VM from the same
C4 calibration passages). Every JSON written under results/final_speed goes into /content/result.json.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/stephxu96/pruneagent.git"
BRANCH = "main"
MODEL = "Qwen/Qwen3-1.7B-Base"
PLAN = "plans/final_agent_qwen3-1.7b_10pct.json"
PREFIX = "10pct"


def sh(cmd: list[str]) -> None:
    """Run a command, forwarding output line by line (sys.stderr has no file descriptor in a Colab kernel)."""
    print("$", " ".join(cmd), file=sys.stderr, flush=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            print(line, end="", file=sys.stderr, flush=True)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def main() -> None:
    os.chdir("/content")
    sh(["git", "clone", "-q", "--branch", BRANCH, REPO, "pruneagent"])
    os.chdir("/content/pruneagent")
    sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
    sh(["uv", "sync", "--locked"])
    sh(["nvidia-smi", "--query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem", "--format=csv,noheader"])

    with open("data_cache/manifest.json") as f:
        committed = json.load(f)["entries"]
    sh(["uv", "run", "pruneagent", "data", "--model", MODEL])
    with open("data_cache/manifest.json") as f:
        rebuilt = json.load(f)["entries"]
    # compare what the manifest records; `data` also builds entries no measurement here uses (e.g. the Wanda-sp
    # reference calibration for 1.7B), which have nothing to compare with
    differ = [k for k in committed if k in rebuilt and rebuilt[k]["sha256"] != committed[k]["sha256"]]
    if differ:
        sys.exit(f"Data cache on the VM differs from the committed manifest: {differ}")

    git_ref = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    combined = {"git_ref": git_ref, "files": {}}

    def collect() -> None:  # write what exists so far, so a later failure still leaves the finished measurements
        for path in sorted(Path("results/final_speed").rglob("*.json")):
            combined["files"][str(path)] = json.loads(path.read_text())
        with open("/content/result.json", "w") as f:
            json.dump(combined, f, indent=2)

    try:
        sh(["bash", "scripts/final_speed_session.sh", "t4", "cuda", PLAN, PREFIX])
    finally:
        collect()
    print(json.dumps({k: {m: v[m]["median"] for m in ("prefill_tok_s", "decode_tok_s") if m in v}
                      for k, v in combined["files"].items()}, indent=2))


if __name__ == "__main__":
    main()
