#!/usr/bin/env bash
set -euo pipefail

# Single-GPU training + evaluation (4 pillars + zero-shot 6 pillars) + ONNX export
GPU_ID=${1:-0}
SEED=${2:-42}

mkdir -p logs results
CUDA_VISIBLE_DEVICES=${GPU_ID} python train.py \
  --exp_name dg_mappo_obs \
  --seed ${SEED} \
  --device cuda \
  --total_iters 1000 \
  --batch_size 256 \
  --episode_len 250 \
  --n_obstacles 4 \
  --Hg 25 \
  --anchor_batch 128 \
  --lambda_g 0.35

RUN_DIR="results/dg_mappo_obs_seed${SEED}"
CUDA_VISIBLE_DEVICES=${GPU_ID} python eval_plot.py --ckpt "${RUN_DIR}/best.pt" --episodes 100 --device cuda
CUDA_VISIBLE_DEVICES=${GPU_ID} python eval_plot.py --ckpt "${RUN_DIR}/best.pt" --episodes 100 --n_obstacles 6 --device cuda
python export_onnx.py --ckpt "${RUN_DIR}/best.pt"
