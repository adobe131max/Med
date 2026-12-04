module load nvidia/cuda/12.9

unset ROCR_VISIBLE_DEVICES

export HF_HUB_OFFLINE=1
export HF_HOME=/dat99/priv/jhliu4/gjz/cache/huggingface
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT=/dat99/priv/jhliu4/gjz/cache/vllm
export TRITON_CACHE_DIR=/dat99/priv/jhliu4/gjz/cache/triton
export RAY_TMPDIR=/dat99/priv/jhliu4/gjz/tmp

bash scripts/train-vgmed-box-mc-hard-4k-seq-opsd-qwen3-vl-2b-instruct.sh
sleep 5m

bash scripts/train-vgmed-box-mc-hard-4k-seq-opsd-qwen3-vl-4b-instruct.sh
sleep 5m

bash scripts/train-vgmed-box-mc-hard-4k-seq-opsd-qwen3-vl-8b-instruct.sh
sleep 5m

bash scripts/train-vgmed-box-mc-hard-4k-seq-answer-hint-opsd-qwen3-vl-2b-instruct.sh
sleep 5m

bash scripts/train-vgmed-box-mc-hard-4k-seq-answer-hint-opsd-qwen3-vl-4b-instruct.sh
sleep 5m

bash scripts/train-vgmed-box-mc-hard-4k-seq-answer-hint-opsd-qwen3-vl-8b-instruct.sh
sleep 5m

bash scripts/train-vgmed-box-mc-full-4k-seq-opsd-qwen3-vl-2b-instruct.sh
sleep 5m

bash scripts/train-vgmed-box-mc-full-4k-seq-opsd-qwen3-vl-4b-instruct.sh
sleep 5m

bash scripts/train-vgmed-box-mc-full-4k-seq-opsd-qwen3-vl-8b-instruct.sh
sleep 5m
