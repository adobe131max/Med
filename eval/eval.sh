#!/bin/bash
#SBATCH --account=jhliu4
#SBATCH --job-name=eval
#SBATCH --partition=priv_jhliu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --output=/dat99/priv/jhliu4/gjz/outs/eval.log
#SBATCH --time=1-00:00:00

module load nvidia/cuda/12.9

export HF_HUB_OFFLINE=1
export HF_HOME=/dat99/priv/jhliu4/gjz/cache/huggingface
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT=/dat99/priv/jhliu4/gjz/cache/vllm
export TRITON_CACHE_DIR=/dat99/priv/jhliu4/gjz/cache/triton

source ~/.bashrc
conda activate /dat99/priv/jhliu4/gjz/envs/vllm32

# python eval.py --model_path /dat99/priv/jhliu4/gjz/models/Qwen3.5-4B --tensor_parallel_size 4
# python eval.py --model_path /dat99/priv/jhliu4/gjz/models/Qwen3.5-9B --tensor_parallel_size 4
# python eval.py --model_path /dat99/priv/jhliu4/gjz/models/Qwen3.8-27B --tensor_parallel_size 4

# python eval.py --model_path /dat99/priv/jhliu4/gjz/models/Qwen3-VL-2B-Instruct --tensor_parallel_size 4
# python eval.py --model_path /dat99/priv/jhliu4/gjz/models/Qwen3-VL-4B-Instruct --tensor_parallel_size 4
# python eval.py --model_path /dat99/priv/jhliu4/gjz/models/Qwen3-VL-8B-Instruct --tensor_parallel_size 4

python eval.py --model_path /dat99/priv/jhliu4/gjz/projects/Vision-OPD/checkpoints/VGMED-BOX-MC-HARD-4K-SEQ-OPSD-Qwen3-VL-2B-Instruct-fix/global_step_23 --output_path v1/VGMED-BOX-MC-HARD-4K-SEQ-OPSD-Qwen3-VL-2B-Instruct-fix.json --tensor_parallel_size 4
python eval.py --model_path /dat99/priv/jhliu4/gjz/projects/Vision-OPD/checkpoints/VGMED-BOX-MC-HARD-4K-SEQ-OPSD-Qwen3-VL-4B-Instruct-fix/global_step_23 --output_path v1/VGMED-BOX-MC-HARD-4K-SEQ-OPSD-Qwen3-VL-4B-Instruct-fix.json --tensor_parallel_size 4

python eval.py --model_path /dat99/priv/jhliu4/gjz/projects/Vision-OPD/checkpoints/VGMED-BOX-MC-HARD-4K-SEQ-ANSWER-HINT-ONLY-OPSD-Qwen3-VL-2B-Instruct-fix/global_step_23 --output_path v1/VGMED-BOX-MC-HARD-4K-SEQ-ANSWER-HINT-ONLY-OPSD-Qwen3-VL-2B-Instruct-fix.json --tensor_parallel_size 4
python eval.py --model_path /dat99/priv/jhliu4/gjz/projects/Vision-OPD/checkpoints/VGMED-BOX-MC-HARD-4K-SEQ-ANSWER-HINT-ONLY-OPSD-Qwen3-VL-4B-Instruct-fix/global_step_23 --output_path v1/VGMED-BOX-MC-HARD-4K-SEQ-ANSWER-HINT-ONLY-OPSD-Qwen3-VL-4B-Instruct-fix.json --tensor_parallel_size 4

python eval.py --model_path /dat99/priv/jhliu4/gjz/projects/Vision-OPD/checkpoints/VGMED-BOX-MC-HARD-4K-SEQ-ANSWER-HINT-OPSD-Qwen3-VL-2B-Instruct-fix/global_step_23 --output_path v1/VGMED-BOX-MC-HARD-4K-SEQ-ANSWER-HINT-OPSD-Qwen3-VL-2B-Instruct-fix.json --tensor_parallel_size 4
python eval.py --model_path /dat99/priv/jhliu4/gjz/projects/Vision-OPD/checkpoints/VGMED-BOX-MC-HARD-4K-SEQ-ANSWER-HINT-OPSD-Qwen3-VL-4B-Instruct-fix/global_step_23 --output_path v1/VGMED-BOX-MC-HARD-4K-SEQ-ANSWER-HINT-OPSD-Qwen3-VL-4B-Instruct-fix.json --tensor_parallel_size 4
