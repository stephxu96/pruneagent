"""Memory and tokens/s of one method from the final 1.7B run (task 4.5): the original model, the agent's model or
Baseline: FLAP at the same size, measured with the speed meter (pruneagent.speed.measure).

    uv run python scripts/final_speed.py <device> <unpruned|agent|flap> <tag> [plan file]

The agent's model is rebuilt from its plan (default plans/final_agent_qwen3-1.7b.json, the 20% run; the 10% run is
plans/final_agent_qwen3-1.7b_10pct.json)
and FLAP is cut to the same size as in the run's checks (baselines.flap_target_bytes), both from the pruning
scores on the C4 calibration passages (cached per device, computed if missing). The unpruned model is dropped
from memory before measuring, so peak memory is the measured model's own. One method per process. Saved in the
project database (evals.save_speed, sitting <tag>) when the run is there (the Mac), and always exported to
results/final_speed/<model>__<method>__<device>__float16__<tag>.json (from Colab, `pruneagent db import` brings it
in).
"""

import json
import sys
from pathlib import Path

from pruneagent import baselines, evals, pruner, runstore, speed
from pruneagent import data as d
from pruneagent import evaluate as ev
from pruneagent.cli import _run_record, _scores
from pruneagent.graph import plan_of_model

MODEL = "Qwen/Qwen3-1.7B-Base"
DTYPE = "float16"
PLAN = Path("plans/final_agent_qwen3-1.7b.json")
OUT = Path("results/final_speed")
RUNS = Path("runs")


def main() -> None:
    device, method, tag = sys.argv[1:4]
    spec = json.loads((Path(sys.argv[4]) if len(sys.argv) > 4 else PLAN).read_text())
    revision = d.read_manifest()["entries"][d.wikitext_name("validation", MODEL)]["tokenizer"]["revision"]
    dense = ev.load_model(MODEL, revision, DTYPE, device)
    extra = {}
    if method == "unpruned":
        net = dense
    else:
        scores = _scores(dense, MODEL, revision, device, DTYPE, None, None)
        if method == "agent":
            net = pruner.prune(dense, spec["plan"], scores)
        elif method == "flap":
            target = baselines.flap_target_bytes(spec["memory_limit_bytes"], spec["weight_bytes"])
            net, out = baselines.flap_at_memory_limit(dense, scores.stats, target)
            if net is None:
                sys.exit(f"Baseline: FLAP cannot reach {target} bytes: {out}")
            extra = {"flap_target_bytes": target, "flap_ratio": out.ratio,
                     "flap_plan": {str(i): p for i, p in plan_of_model(net, dense.config).items()}}
        else:
            sys.exit(f"unknown method {method!r}")
        del dense, scores
        ev.free_memory(device)
    print(f"{method}: {MODEL} on {device}, tag {tag}", flush=True)
    prompt = d.load_tokens(d.wikitext_name("validation", MODEL))
    r = speed.measure(net, device, prompt)
    record = {"method": method, "run": spec["run"], **_run_record(MODEL, revision, device, DTYPE, 0),
              "prompt": f"first {r['settings']['prompt_len']} tokens of {d.wikitext_name('validation', MODEL)}",
              "device_name": speed.machine_info(device)["device_name"], **extra, **r}
    record.pop("seqlen")
    for key in ("prefill_tok_s", "decode_tok_s"):
        s = r[key]
        print(f"  {key:<14} median {s['median']:9.1f}  spread {s['spread']:.2%}", flush=True)
    if r["peak_memory_bytes"] is not None:
        print(f"  peak memory    {r['peak_memory_bytes'] / 1e9:.3f} GB (weights {r['weight_bytes'] / 1e9:.3f} GB)")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{d.slug(MODEL)}__{method}__{device}__{DTYPE}__{tag}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")  # the committed export people read
    if spec["run"] in {r.run_id for r in runstore.list_runs(RUNS)}:
        evals.save_speed(RUNS, record, tag)
        print(f"Saved sitting {tag} of {method} on {device} for run {spec['run']} (export: {path})", flush=True)
    else:
        print(f"Saved {path} (no run {spec['run']} here: bring it back with `pruneagent db import`)", flush=True)


if __name__ == "__main__":
    main()
