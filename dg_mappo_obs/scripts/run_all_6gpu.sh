#!/usr/bin/env bash
set -euo pipefail

# Launch expanded-arena square-pillar obstacle suite across 6x NVIDIA L20 (1 pipeline per GPU)
mkdir -p logs results

echo "[6-GPU Obstacle Suite] Launching jobs on GPUs 0..5..."

# GPU 0: DG-MAPPO (Full method, 4 square pillars, 3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=0 python train.py \
      --exp_name dg_mappo_obs --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --Hg 25 --anchor_batch 128 --lambda_g 0.35
    CUDA_VISIBLE_DEVICES=0 python eval_plot.py --ckpt "results/dg_mappo_obs_seed${SEED}/best.pt" --episodes 100 --device cuda
    CUDA_VISIBLE_DEVICES=0 python eval_plot.py --ckpt "results/dg_mappo_obs_seed${SEED}/best.pt" --episodes 100 --n_obstacles 6 --device cuda
  done
) > logs/gpu0_dg_mappo_obs.log 2>&1 &

# GPU 1: Baseline - Pure MAPPO (3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=1 python train.py \
      --exp_name pure_mappo_obs --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --lambda_g 0.0
    CUDA_VISIBLE_DEVICES=1 python eval_plot.py --ckpt "results/pure_mappo_obs_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/gpu1_pure_mappo_obs.log 2>&1 &

# GPU 2: Baseline - Pure DiffGame (3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=2 python train.py \
      --exp_name pure_diffgame_obs --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --Hg 25 --anchor_batch 128 --lambda_g 0.50 --no_mappo
    CUDA_VISIBLE_DEVICES=2 python eval_plot.py --ckpt "results/pure_diffgame_obs_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/gpu2_pure_diffgame_obs.log 2>&1 &

# GPU 3: Ablation - w/o Safety Decoupling (3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=3 python train.py \
      --exp_name abl_couple_safety_obs --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --Hg 25 --anchor_batch 128 --lambda_g 0.35 --couple_safety
    CUDA_VISIBLE_DEVICES=3 python eval_plot.py --ckpt "results/abl_couple_safety_obs_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/gpu3_couple_safety_obs.log 2>&1 &

# GPU 4: Ablations - w/o Hull Score & Mean Distance
(
  for SEED in 42 43; do
    CUDA_VISIBLE_DEVICES=4 python train.py \
      --exp_name abl_no_hull_obs --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --Hg 25 --anchor_batch 128 --lambda_g 0.35 --no_hull
    CUDA_VISIBLE_DEVICES=4 python eval_plot.py --ckpt "results/abl_no_hull_obs_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
  for SEED in 42 43; do
    CUDA_VISIBLE_DEVICES=4 python train.py \
      --exp_name abl_mean_dist_obs --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --Hg 25 --anchor_batch 128 --lambda_g 0.35 --mean_dist
    CUDA_VISIBLE_DEVICES=4 python eval_plot.py --ckpt "results/abl_mean_dist_obs_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/gpu4_hull_meandist_obs.log 2>&1 &

# GPU 5: Sensitivity - Rollout Horizon H_g in {10, 20, 30, 50}
(
  for HG in 10 20 30 50; do
    CUDA_VISIBLE_DEVICES=5 python train.py \
      --exp_name sens_obs_Hg${HG} --seed 42 --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --Hg ${HG} --anchor_batch 128 --lambda_g 0.35
    CUDA_VISIBLE_DEVICES=5 python eval_plot.py --ckpt "results/sens_obs_Hg${HG}_seed42/best.pt" --episodes 100 --device cuda
  done
) > logs/gpu5_sensitivity_obs.log 2>&1 &

echo "[6-GPU Obstacle Suite] All 6 pipelines started in background."
wait
echo "[6-GPU Obstacle Suite] All jobs finished!"
