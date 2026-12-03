#!/bin/bash
#SBATCH --account=jhliu4
#SBATCH --job-name=mc
#SBATCH --partition=priv_a100x8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --output=/dat99/priv/jhliu4/gjz/outs/mc.log
#SBATCH --time=1-00:00:00

module load nvidia/cuda/12.9

export HF_HUB_OFFLINE=1
export HF_HOME=/dat99/priv/jhliu4/gjz/cache/huggingface
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT=/dat99/priv/jhliu4/gjz/cache/vllm

source ~/.bashrc
conda activate /dat99/priv/jhliu4/gjz/envs/vllm32

# python generate_mc_options.py --manifest outputs/vgmed_manifest.jsonl --use-original-image
python generate_mc_answers.py --input outputs/vgmed_mc_options.jsonl
