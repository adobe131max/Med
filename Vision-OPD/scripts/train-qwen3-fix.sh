#!/bin/bash
#SBATCH --account=jhliu4
#SBATCH --job-name=train
#SBATCH --partition=priv_a100x8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --output=/dat99/priv/jhliu4/gjz/outs/train.log
#SBATCH --time=7-00:00:00

module load nvidia/cuda/12.9

source ~/.bashrc
conda activate /dat99/priv/jhliu4/gjz/envs/vision-opd

unset ROCR_VISIBLE_DEVICES

export HF_HUB_OFFLINE=1
export HF_HOME=/dat99/priv/jhliu4/gjz/cache/huggingface
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT=/dat99/priv/jhliu4/gjz/cache/vllm
export TRITON_CACHE_DIR=/dat99/priv/jhliu4/gjz/cache/triton
export RAY_TMPDIR=/dat99/priv/jhliu4/gjz/tmp

# bash scripts/train-vgmed-box-mc-hard-4k-seq-answer-hint-only-opsd-qwen3-vl-2b-instruct-fix.sh
# bash scripts/train-vgmed-box-mc-hard-4k-seq-answer-hint-only-opsd-qwen3-vl-4b-instruct-fix.sh
# bash scripts/train-vgmed-box-mc-hard-4k-seq-answer-hint-opsd-qwen3-vl-2b-instruct-fix.sh
# bash scripts/train-vgmed-box-mc-hard-4k-seq-answer-hint-opsd-qwen3-vl-4b-instruct-fix.sh
# bash scripts/train-vgmed-box-mc-hard-4k-seq-opsd-qwen3-vl-2b-instruct-fix.sh
# bash scripts/train-vgmed-box-mc-hard-4k-seq-opsd-qwen3-vl-4b-instruct-fix.sh

bash scripts/merge_checkpoint.sh
