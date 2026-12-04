#!/usr/bin/env bash

set -euo pipefail

merge_checkpoint() {
  local base_dir="$1"
  local actor_dir="${base_dir}/actor"

  if [ ! -d "${actor_dir}" ]; then
    echo "Actor checkpoint directory not found: ${actor_dir}" >&2
    exit 1
  fi

  echo "Merging ${actor_dir} -> ${base_dir}"

  # Remove previously merged top-level files so verl can overwrite the target
  # directory cleanly while keeping the original actor shards intact.
  find "${base_dir}" -mindepth 1 -maxdepth 1 -type f -print -delete

  python3 -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${actor_dir}" \
    --target_dir "${base_dir}"

  echo "Merge completed: ${base_dir}"
}

for BASE_DIR in \
  /dat99/priv/jhliu4/gjz/projects/Vision-OPD/checkpoints/VGMED-BOX-MC-HARD-4K-SEQ-ANSWER-HINT-ONLY-OPSD-Qwen3-VL-2B-Instruct-fix/global_step_23 \
  /dat99/priv/jhliu4/gjz/projects/Vision-OPD/checkpoints/VGMED-BOX-MC-HARD-4K-SEQ-ANSWER-HINT-ONLY-OPSD-Qwen3-VL-4B-Instruct-fix/global_step_23 \
  /dat99/priv/jhliu4/gjz/projects/Vision-OPD/checkpoints/VGMED-BOX-MC-HARD-4K-SEQ-ANSWER-HINT-OPSD-Qwen3-VL-2B-Instruct-fix/global_step_23 \
  /dat99/priv/jhliu4/gjz/projects/Vision-OPD/checkpoints/VGMED-BOX-MC-HARD-4K-SEQ-ANSWER-HINT-OPSD-Qwen3-VL-4B-Instruct-fix/global_step_23 \
  /dat99/priv/jhliu4/gjz/projects/Vision-OPD/checkpoints/VGMED-BOX-MC-HARD-4K-SEQ-OPSD-Qwen3-VL-2B-Instruct-fix/global_step_23 \
  /dat99/priv/jhliu4/gjz/projects/Vision-OPD/checkpoints/VGMED-BOX-MC-HARD-4K-SEQ-OPSD-Qwen3-VL-4B-Instruct-fix/global_step_23
do
  merge_checkpoint "${BASE_DIR}"
done
