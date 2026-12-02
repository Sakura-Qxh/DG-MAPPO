#!/usr/bin/env bash
set -euo pipefail

# Single-GPU training + evaluation + ONNX export (recommended first run on server)
GPU_ID=${1:-0}
SEED=${2:-42}

mkdir -p logs results
CUDA_VISIBLE_DEVICES=${GPU_ID} python train.py \
  --exp_name dg_mappo_3d \
  --seed ${SEED} \
  --device cuda \
  --total_iters 1000 \
  --batch_size 256 \
  --Hg 25 \
  --anchor_batch 128 \
  --lambda_g 0.35 \
  --eval_interval 100 \
  --eval_episodes 100

RUN_DIR="results/dg_mappo_3d_seed${SEED}"
CUDA_VISIBLE_DEVICES=${GPU_ID} python eval_plot.py --ckpt "${RUN_DIR}/best.pt" --episodes 100 --device cuda
python export_onnx.py --ckpt "${RUN_DIR}/best.pt"
