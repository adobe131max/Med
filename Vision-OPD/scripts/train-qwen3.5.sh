#!/bin/bash
#SBATCH --account=jhliu4
#SBATCH --job-name=train
#SBATCH --partition=priv_a100x8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --output=/dat99/priv/jhliu4/gjz/outs/opd.log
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

ray stop --force
sleep 20m
bash scripts/train-vgmed-box-open-opsd-qwen3.5-0.8b.sh

ray stop --force
sleep 20m
bash scripts/train-vgmed-box-open-opsd-qwen3.5-0.8b.sh

ray stop --force
sleep 20m
bash scripts/train-vgmed-box-mc-opsd-qwen3.5-0.8b.sh

ray stop --force
sleep 20m
bash scripts/train-vgmed-box-open-opsd-qwen3.5-2b.sh

ray stop --force
sleep 20m
bash scripts/train-vgmed-box-mc-opsd-qwen3.5-2b.sh

ray stop --force
sleep 20m
bash scripts/train-vgmed-box-open-opsd-qwen3.5-4b.sh

ray stop --force
sleep 20m
bash scripts/train-vgmed-box-mc-opsd-qwen3.5-4b.sh

# box/box-answer  红框/红框+答案
# open/mc         开放格式/选择题格式数据
# fixed           teacher不更新
# box-open-opsd-qwen3.5-0.8b
# box-open-opsd-qwen3.5-0.8b-fixed
# box-mc-opsd-qwen3.5-0.8b
# box-mc-opsd-qwen3.5-0.8b-fixed
# box-answer-open-opsd-qwen3.5-0.8b
# box-answer-open-opsd-qwen3.5-0.8b-fixed
# box-answer-mc-opsd-qwen3.5-0.8b
# box-answer-mc-opsd-qwen3.5-0.8b-fixed
# 2b
# 4b
# 9b
