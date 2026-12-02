#!/usr/bin/env bash
set -euo pipefail

# Launch full 1000-iter paper experiment suite across ANY 3 free GPUs (2 lightweight jobs per GPU)
# Usage: bash scripts/run_all_3gpu.sh [GPU_A] [GPU_B] [GPU_C]
# Default: GPUs 3, 4, 5
GPU_A=${1:-3}
GPU_B=${2:-4}
GPU_C=${3:-5}

mkdir -p logs results
echo "[3-GPU Suite] Launching 6 pipelines across GPUs ${GPU_A}, ${GPU_B}, ${GPU_C} (1000 iters each)..."

# Pipeline 1 on GPU_A: DG-MAPPO (Full method, 3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=${GPU_A} python train.py \
      --exp_name dg_mappo_3d --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --Hg 25 --anchor_batch 128 --lambda_g 0.35 \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=${GPU_A} python eval_plot.py --ckpt "results/dg_mappo_3d_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
  python export_onnx.py --ckpt "results/dg_mappo_3d_seed42/best.pt"
) > logs/p1_dg_mappo.log 2>&1 &

# Pipeline 2 on GPU_A: Baseline - Pure MAPPO (lambda_g = 0, 3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=${GPU_A} python train.py \
      --exp_name pure_mappo_3d --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --lambda_g 0.0 \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=${GPU_A} python eval_plot.py --ckpt "results/pure_mappo_3d_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/p2_pure_mappo.log 2>&1 &

# Pipeline 3 on GPU_B: Baseline - Pure DiffGame (no MAPPO, 3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=${GPU_B} python train.py \
      --exp_name pure_diffgame_3d --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --Hg 25 --anchor_batch 128 --lambda_g 0.50 --no_mappo \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=${GPU_B} python eval_plot.py --ckpt "results/pure_diffgame_3d_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/p3_pure_diffgame.log 2>&1 &

# Pipeline 4 on GPU_B: Ablation - w/o Safety Decoupling (3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=${GPU_B} python train.py \
      --exp_name abl_couple_safety --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --Hg 25 --anchor_batch 128 --lambda_g 0.35 --couple_safety \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=${GPU_B} python eval_plot.py --ckpt "results/abl_couple_safety_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/p4_couple_safety.log 2>&1 &

# Pipeline 5 on GPU_C: Ablations - w/o Hull Score & Mean Distance (2 seeds each)
(
  for SEED in 42 43; do
    CUDA_VISIBLE_DEVICES=${GPU_C} python train.py \
      --exp_name abl_no_hull --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --Hg 25 --anchor_batch 128 --lambda_g 0.35 --no_hull \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=${GPU_C} python eval_plot.py --ckpt "results/abl_no_hull_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
  for SEED in 42 43; do
    CUDA_VISIBLE_DEVICES=${GPU_C} python train.py \
      --exp_name abl_mean_dist --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --Hg 25 --anchor_batch 128 --lambda_g 0.35 --mean_dist \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=${GPU_C} python eval_plot.py --ckpt "results/abl_mean_dist_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/p5_hull_meandist.log 2>&1 &

# Pipeline 6 on GPU_C: Sensitivity - Rollout Horizon H_g in {10, 20, 30, 50}
(
  for HG in 10 20 30 50; do
    CUDA_VISIBLE_DEVICES=${GPU_C} python train.py \
      --exp_name sens_Hg${HG} --seed 42 --device cuda \
      --total_iters 1000 --batch_size 256 --Hg ${HG} --anchor_batch 128 --lambda_g 0.35 \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=${GPU_C} python eval_plot.py --ckpt "results/sens_Hg${HG}_seed42/best.pt" --episodes 100 --device cuda
  done
) > logs/p6_sensitivity.log 2>&1 &

echo "[3-GPU Suite] All 6 pipelines started on GPUs ${GPU_A}, ${GPU_B}, ${GPU_C}."
echo "Monitor progress with: tail -f logs/p1_dg_mappo.log"
echo "Summary of EVAL metrics: grep 'EVAL' logs/p*.log"
wait
echo "[3-GPU Suite] All 20 experiments finished!"
