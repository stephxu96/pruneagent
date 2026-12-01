#!/usr/bin/env bash
# Memory and tokens/s for every method of the final 1.7B run (task 4.5): the original model, the agent's model and
# Baseline: FLAP at the same size, each measured twice in separate processes (tags a and b). Measurements already
# in results/final_speed are skipped, so a rerun picks up where it stopped.
#
#   scripts/mac_gpu.sh scripts/final_speed_session.sh m4 mps     # Mac: hold the GPU lock throughout
#   scripts/final_speed_session.sh t4 cuda                       # Colab T4 (scripts/colab_final_speed.py)
#   scripts/final_speed_session.sh t4 cuda plans/final_agent_qwen3-1.7b_10pct.json 10pct   # another run's plan;
#                                                                  # tags become 10pct-a, 10pct-b
set -euo pipefail
name=$1 device=$2 plan=${3:-plans/final_agent_qwen3-1.7b.json} prefix=${4:-}
out=results/final_speed
uv run pruneagent device-test --name "$name" --device "$device" --results "$out/devices"
for tag in ${prefix:+$prefix-}a ${prefix:+$prefix-}b; do
  for method in unpruned agent flap; do
    if [[ -f $out/qwen3-1.7b-base__${method}__${device}__float16__${tag}.json ]]; then
      echo "[final_speed] $method $tag already measured on $device" >&2
      continue
    fi
    uv run python scripts/final_speed.py "$device" "$method" "$tag" "$plan"
  done
done
