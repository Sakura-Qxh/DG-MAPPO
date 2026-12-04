#!/usr/bin/env bash
set -euo pipefail

# Launch expanded-arena square-pillar obstacle suite across 3 GPUs (2 pipelines per GPU)
mkdir -p logs results

echo "[3-GPU Obstacle Suite] Launching jobs on GPUs 0, 1, 2..."

# GPU 0 - Pipeline 1: DG-MAPPO (Full method, 4 square pillars, 3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=0 python train.py \
      --exp_name dg_mappo_obs --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --Hg 25 --anchor_batch 128 --lambda_g 0.35
    CUDA_VISIBLE_DEVICES=0 python eval_plot.py --ckpt "results/dg_mappo_obs_seed${SEED}/best.pt" --episodes 100 --device cuda
    CUDA_VISIBLE_DEVICES=0 python eval_plot.py --ckpt "results/dg_mappo_obs_seed${SEED}/best.pt" --episodes 100 --n_obstacles 6 --device cuda
  done
) > logs/p0_dg_mappo_obs.log 2>&1 &

# GPU 0 - Pipeline 2: Baseline - Pure MAPPO (lambda_g = 0, 3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=0 python train.py \
      --exp_name pure_mappo_obs --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --lambda_g 0.0
    CUDA_VISIBLE_DEVICES=0 python eval_plot.py --ckpt "results/pure_mappo_obs_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/p1_pure_mappo_obs.log 2>&1 &

# GPU 1 - Pipeline 3: Baseline - Pure DiffGame (no MAPPO, 3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=1 python train.py \
      --exp_name pure_diffgame_obs --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --Hg 25 --anchor_batch 128 --lambda_g 0.50 --no_mappo
    CUDA_VISIBLE_DEVICES=1 python eval_plot.py --ckpt "results/pure_diffgame_obs_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/p2_pure_diffgame_obs.log 2>&1 &

# GPU 1 - Pipeline 4: Ablation - w/o Safety Decoupling (3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=1 python train.py \
      --exp_name abl_couple_safety_obs --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --Hg 25 --anchor_batch 128 --lambda_g 0.35 --couple_safety
    CUDA_VISIBLE_DEVICES=1 python eval_plot.py --ckpt "results/abl_couple_safety_obs_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/p3_couple_safety_obs.log 2>&1 &

# GPU 2 - Pipeline 5: Ablations - w/o Hull Score & Mean Distance (2 seeds each)
(
  for SEED in 42 43; do
    CUDA_VISIBLE_DEVICES=2 python train.py \
      --exp_name abl_no_hull_obs --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --Hg 25 --anchor_batch 128 --lambda_g 0.35 --no_hull
    CUDA_VISIBLE_DEVICES=2 python eval_plot.py --ckpt "results/abl_no_hull_obs_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
  for SEED in 42 43; do
    CUDA_VISIBLE_DEVICES=2 python train.py \
      --exp_name abl_mean_dist_obs --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --Hg 25 --anchor_batch 128 --lambda_g 0.35 --mean_dist
    CUDA_VISIBLE_DEVICES=2 python eval_plot.py --ckpt "results/abl_mean_dist_obs_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/p4_hull_meandist_obs.log 2>&1 &

# GPU 2 - Pipeline 6: Sensitivity - Rollout Horizon H_g in {10, 20, 30, 50}
(
  for HG in 10 20 30 50; do
    CUDA_VISIBLE_DEVICES=2 python train.py \
      --exp_name sens_obs_Hg${HG} --seed 42 --device cuda \
      --total_iters 1000 --batch_size 256 --episode_len 220 --n_obstacles 4 \
      --Hg ${HG} --anchor_batch 128 --lambda_g 0.35
    CUDA_VISIBLE_DEVICES=2 python eval_plot.py --ckpt "results/sens_obs_Hg${HG}_seed42/best.pt" --episodes 100 --device cuda
  done
) > logs/p5_sensitivity_obs.log 2>&1 &

echo "[3-GPU Obstacle Suite] All 6 pipelines started in background."
wait
echo "[3-GPU Obstacle Suite] All jobs finished!"
